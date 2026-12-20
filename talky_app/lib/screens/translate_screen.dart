import 'dart:async';

import 'package:flutter/material.dart';

import '../app_state.dart';
import '../app_theme.dart';
import '../hand_source.dart';
import '../hand_source_factory.dart';
import '../jz_detector.dart';
import '../kata_classifier.dart';
import '../sibi_classifier.dart';
import '../sibi_normalizer.dart';

enum _ModeDeteksi { otomatis, huruf, kata }

class _LiveBadgeData {
  final String label;
  final double? confidence;
  final double progress;
  final bool isWord;

  const _LiveBadgeData({
    required this.label,
    this.confidence,
    this.progress = 0.0,
    this.isWord = false,
  });
}

class TranslateScreen extends StatefulWidget {
  const TranslateScreen({super.key});

  @override
  State<TranslateScreen> createState() => _TranslateScreenState();
}

class _TranslateScreenState extends State<TranslateScreen> {
  // Samakan dengan data latih: true jika 01_collect_data.py memakai cv2.flip.
  static const bool cerminUntukModel = true;

  // Parameter stabilisasi Abjad (selaras acuan Python CONFIDENCE_THRESHOLD = 0.60)
  static const double ambangYakinAbjad = 0.60;
  static const int jendelaAbjad = 5;
  static const int minSuaraAbjad = 4;
  static const int tahanAbjadMs = 750;

  // Parameter stabilisasi Kata Sapaan (1D-CNN [30, 132])
  static const int panjangSekuensKata = 30;
  static const int jendelaKata = 5;
  static const int cooldownKataMs = 1500;

  // Parameter Hybrid Router (Gerak vs Diam)
  static const int warmupMs = 320;
  static const int resetHilangMs = 450;
  static const int autoSpaceMs = 1400;
  static const double ambangDiam = 0.018;

  _ModeDeteksi _mode = _ModeDeteksi.otomatis;

  final SibiClassifier _classifier = SibiClassifier();
  final KataClassifier _kataClassifier = KataClassifier();
  final JzDetector _jzDetector = JzDetector();
  final HandSource _source = createHandSource();
  final ValueNotifier<_LiveBadgeData?> _badgeNotifier = ValueNotifier(null);
  final ScrollController _hasilScroll = ScrollController();

  Timer? _timer;
  bool _sedangProses = false;

  bool _aktif = false;
  bool _memulai = false;
  bool _depan = true;
  String? _pesanError;

  String _hasil = '';
  String _hurufTerakhir = '-';
  bool _sedangMengeja = false;

  // State stabilisasi Abjad
  final List<String> _suara = [];
  String? _kandidat;
  DateTime? _kandidatSejak;
  bool _sudahDitulis = false;
  double _progres = 0;

  // State Hybrid Router & Kata Sapaan
  DateTime? _tanganMasukSejak;
  DateTime? _tanganHilangSejak;
  DateTime? _kataCooldownSampai;
  KataFrameSample? _prevSlots;
  int _quietFrames = 0;
  int _singleHandStreak = 0;
  DateTime? _lastTwoHandAt;
  final List<KataFrameSample> _kataBuffer = [];
  final List<double> _motionBuffer = [];
  final List<String> _kataSuara = [];

  @override
  void initState() {
    super.initState();
    _preloadModel();
  }

  Future<void> _preloadModel() async {
    try {
      await Future.wait([
        if (!_classifier.isReady) _classifier.init(),
        if (!_kataClassifier.isReady) _kataClassifier.init(),
      ]);
      _konfigurasiJz();
    } catch (_) {
      // Penanganan error akan ditampilkan saat pengguna menekan Mulai kamera
    }
  }

  void _konfigurasiJz() {
    final aktif = <String>{};
    if (!_classifier.labels.contains('J')) aktif.add('J');
    if (!_classifier.labels.contains('Z')) aktif.add('Z');
    _jzDetector.enabledLetters = aktif;
  }

  @override
  void dispose() {
    _timer?.cancel();
    _source.stop();
    _classifier.close();
    _kataClassifier.close();
    _badgeNotifier.dispose();
    _hasilScroll.dispose();
    tanganTerdeteksi.value = false;
    super.dispose();
  }

  void _info(String pesan) {
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(pesan)));
  }

  Future<void> _mulai() async {
    setState(() {
      _memulai = true;
      _pesanError = null;
    });
    try {
      await Future.wait([
        if (!_classifier.isReady) _classifier.init(),
        if (!_kataClassifier.isReady) _kataClassifier.init(),
      ]);
      _konfigurasiJz();
      await _source.setNumHands(2);
      await _source.start(depan: _depan);
      _timer?.cancel();
      _timer = Timer.periodic(const Duration(milliseconds: 85), (_) => _proses());
      if (mounted) setState(() => _aktif = true);
    } catch (e) {
      _pesanError = 'Gagal membuka kamera: $e\n'
          'Pastikan izin kamera diberikan pada aplikasi.';
    } finally {
      if (mounted) setState(() => _memulai = false);
    }
  }

  Future<void> _berhenti() async {
    _timer?.cancel();
    await _source.stop();
    _resetSemuaPelacakan();
    tanganTerdeteksi.value = false;
    if (mounted) {
      setState(() => _aktif = false);
    }
  }

  Future<void> _gantiKamera() async {
    if (!_aktif || _memulai) {
      _info('Nyalakan kamera dulu');
      return;
    }
    setState(() => _memulai = true);
    _resetSemuaPelacakan();
    _depan = !_depan;
    try {
      await _source.start(depan: _depan);
      if (mounted) {
        _info(_depan ? 'Kamera depan aktif' : 'Kamera belakang aktif');
      }
    } catch (e) {
      _depan = !_depan;
      _info('Gagal beralih kamera: $e');
    } finally {
      if (mounted) setState(() => _memulai = false);
    }
  }

  void _resetSemuaPelacakan() {
    _resetPengenalanAbjad();
    _resetKataBuffer();
    _jzDetector.reset();
    _tanganMasukSejak = null;
    _tanganHilangSejak = null;
    _prevSlots = null;
    _quietFrames = 0;
    _singleHandStreak = 0;
    _lastTwoHandAt = null;
    _badgeNotifier.value = null;
  }

  void _resetPengenalanAbjad() {
    _suara.clear();
    _kandidat = null;
    _kandidatSejak = null;
    _sudahDitulis = false;
    _progres = 0;
  }

  void _resetKataBuffer() {
    _kataBuffer.clear();
    _motionBuffer.clear();
    _kataSuara.clear();
  }

  void _proses() {
    if (!_aktif || _memulai || _sedangProses) return;
    _sedangProses = true;
    try {
      final rawSamples = _source.detectMultiWithHandedness();
      final validSamples =
          rawSamples.where((h) => h.landmarks.length == 63).take(2).toList();

      if (validSamples.isEmpty) {
        _tanganHilang();
        return;
      }

      final sekarang = DateTime.now();
      if (_tanganHilangSejak != null) {
        final jedaHilang = sekarang.difference(_tanganHilangSejak!).inMilliseconds;
        if (jedaHilang > resetHilangMs) {
          _tanganMasukSejak = sekarang;
          _resetPengenalanAbjad();
          _resetKataBuffer();
          _prevSlots = null;
          _quietFrames = 0;
          _singleHandStreak = 0;
          _lastTwoHandAt = null;
        }
        _tanganHilangSejak = null;
      } else {
        _tanganMasukSejak ??= sekarang;
      }

      final cermin = _depan && cerminUntukModel;
      final modelHands = <DetectedHand>[];
      for (final sample in validSamples) {
        final mentah = sample.landmarks;
        final pts = <Landmark3D>[];
        for (var i = 0; i < 21; i++) {
          final x = mentah[i * 3];
          final y = mentah[i * 3 + 1];
          final z = mentah[i * 3 + 2];
          pts.add(Landmark3D(x: cermin ? 1 - x : x, y: y, z: z));
        }
        String? hd = sample.handedness;
        if (cermin && hd != null) {
          hd = hd == 'Left' ? 'Right' : (hd == 'Right' ? 'Left' : hd);
        }
        modelHands.add(DetectedHand(landmarks: pts, handedness: hd));
      }

      if (modelHands.length >= 2) {
        _singleHandStreak = 0;
        _lastTwoHandAt = sekarang;
      } else {
        _singleHandStreak++;
      }

      final wristsClose = modelHands.length >= 2 &&
          (modelHands[0].landmarks[0].x - modelHands[1].landmarks[0].x).abs() < 0.14;
      final hasExplicitHd = wristsClose &&
          modelHands[0].handedness != null &&
          modelHands[1].handedness != null &&
          modelHands[0].handedness != modelHands[1].handedness;

      final primaryPts = modelHands.first.landmarks;
      final slots = SibiNormalizer.alignWithPrevious(
        SibiNormalizer.extractTwoHandSlots(modelHands),
        _prevSlots,
        hasExplicitHandedness: hasExplicitHd,
      );
      tanganTerdeteksi.value = true;

      // Entry Warm-up Guard: tahan pembacaan saat tangan baru masuk frame
      if (sekarang.difference(_tanganMasukSejak!).inMilliseconds < warmupMs) {
        _prevSlots = slots;
        _quietFrames = 0;
        _badgeNotifier.value = const _LiveBadgeData(label: 'Siapkan pose...');
        return;
      }

      final stepMotion = SibiNormalizer.computeSlotMotion(slots, _prevSlots);
      _prevSlots = slots;

      final size = _source.videoSize;
      final w = size.width > 0 ? size.width : 480.0;
      final h = size.height > 0 ? size.height : 640.0;

      // 1. Cek huruf gerak J / Z (aktif di mode Otomatis atau Huruf, hanya 1 tangan)
      if (_mode != _ModeDeteksi.kata &&
          _jzDetector.enabledLetters.isNotEmpty &&
          modelHands.length == 1) {
        final detectedJz = _jzDetector.update(primaryPts, w, h);
        final activeJz = detectedJz ?? _jzDetector.current();

        if (detectedJz != null) {
          _tulisHuruf(detectedJz);
          _resetPengenalanAbjad();
          _resetKataBuffer();
        }

        if (activeJz != null) {
          _badgeNotifier.value = _LiveBadgeData(
            label: activeJz,
            confidence: 1.0,
            progress: 1.0,
          );
          return;
        }
      }

      // 2. Pantau kondisi diam vs bergerak dan isi buffer Kata Sapaan (jika bukan mode Huruf)
      var adaGerakKata = false;
      if (_mode != _ModeDeteksi.huruf) {
        if (stepMotion <= ambangDiam) {
          _quietFrames++;
          if (_quietFrames >= 10 && _kataSuara.isNotEmpty) {
            _kataSuara.clear();
          }
          if (_quietFrames >= 16 && _kataBuffer.isNotEmpty) {
            _resetKataBuffer();
          }
        } else {
          _quietFrames = 0;
        }

        if (slots.hasAnyHand) {
          _kataBuffer.add(slots);
          _motionBuffer.add(stepMotion);
          if (_kataBuffer.length > panjangSekuensKata) _kataBuffer.removeAt(0);
          if (_motionBuffer.length > panjangSekuensKata) _motionBuffer.removeAt(0);
        }

        final sedangCooldownKata = _kataCooldownSampai != null &&
            sekarang.isBefore(_kataCooldownSampai!);

        final khususKata = _mode == _ModeDeteksi.kata;
        final minFrames = khususKata ? 16 : 20;
        final minSuara = khususKata ? 3 : 4;
        final minMargin = khususKata ? 0.20 : 0.28;
        final minConfKata = khususKata
            ? (modelHands.length >= 2 ? 0.72 : 0.76)
            : (modelHands.length >= 2 ? 0.84 : 0.86);

        final trimmedKata = SibiNormalizer.extractActiveGestureWindow(
          _kataBuffer,
          _motionBuffer,
          minFrames: minFrames,
        );

        adaGerakKata = _quietFrames < 8 &&
            SibiNormalizer.isDynamicWordMotion(
              frames: trimmedKata.frames,
              motionHistory: trimmedKata.motions,
              minActiveFrames: minFrames,
              minFullWristRange: khususKata ? 0.065 : 0.085,
              minScaleRatio: khususKata ? 1.16 : 1.22,
              minShapeSpread: khususKata ? 0.085 : 0.11,
            );

        // 3. Jalur Kata Sapaan (1D-CNN [1, 30, 132])
        if (_kataClassifier.isReady &&
            !sedangCooldownKata &&
            trimmedKata.frames.length >= minFrames &&
            adaGerakKata) {
          var kr = _kataClassifier.predictSequence(
            SibiNormalizer.buildKataSequenceFeatures(
              trimmedKata.frames,
              sequenceLength: panjangSekuensKata,
              resampleShort: true,
            ),
          );

          final hanyaTanganKiri = trimmedKata.frames
              .every((f) => f.rightSlot == null && f.leftSlot != null);
          if (hanyaTanganKiri && (kr == null || kr.confidence < 0.75)) {
            final alt = _kataClassifier.predictSequence(
              SibiNormalizer.buildKataSequenceFeatures(
                SibiNormalizer.mirrorLeftToRightSlot(trimmedKata.frames),
                sequenceLength: panjangSekuensKata,
                resampleShort: true,
              ),
            );
            if (alt != null && (kr == null || alt.confidence > kr.confidence)) {
              kr = alt;
            }
          }

          if (kr != null &&
              kr.confidence >= minConfKata &&
              kr.margin >= minMargin) {
            _kataSuara.add(kr.displayWord);
            if (_kataSuara.length > jendelaKata) _kataSuara.removeAt(0);

            final hitung = <String, int>{};
            for (final w in _kataSuara) {
              hitung[w] = (hitung[w] ?? 0) + 1;
            }
            final terbanyak =
                hitung.entries.reduce((a, b) => a.value >= b.value ? a : b);

            if (terbanyak.value >= minSuara) {
              _tulisKata(terbanyak.key);
              _kataCooldownSampai =
                  sekarang.add(const Duration(milliseconds: cooldownKataMs));
              _resetKataBuffer();
              _resetPengenalanAbjad();
              _jzDetector.reset();
              _badgeNotifier.value = _LiveBadgeData(
                label: terbanyak.key,
                confidence: kr.confidence,
                progress: 1.0,
                isWord: true,
              );
              return;
            }
          } else {
            _kataSuara.add('-');
            if (_kataSuara.length > jendelaKata) _kataSuara.removeAt(0);
          }

          if (kr != null && kr.confidence >= 0.55) {
            _badgeNotifier.value = _LiveBadgeData(
              label: kr.displayWord,
              confidence: kr.confidence,
              progress:
                  (_kataSuara.where((w) => w == kr!.displayWord).length / minSuara)
                      .clamp(0.0, 1.0),
              isWord: true,
            );
            return;
          }
        }
      }

      if (_mode == _ModeDeteksi.kata) {
        _badgeNotifier.value = _LiveBadgeData(
          label: adaGerakKata ? 'Membaca kata...' : 'Gerakkan kata...',
        );
        return;
      }

      // 4. Jalur Ejaan Abjad (MLP 63 SIBI atau 126 BISINDO)
      // Lindungi deteksi 2 tangan dari kedipan oklusi sesaat (1-2 frame hilang 1 tangan, mis. huruf D)
      final baruSajaDuaTangan = _lastTwoHandAt != null &&
          sekarang.difference(_lastTwoHandAt!).inMilliseconds < 350;
      if (modelHands.length == 1 &&
          _singleHandStreak < 3 &&
          baruSajaDuaTangan) {
        if (_kandidat != null) {
          _badgeNotifier.value = _LiveBadgeData(
            label: _kandidat!,
            progress: _progres,
          );
        }
        return;
      }

      PredictionResult? r;
      if (_classifier.isReady) {
        if (_classifier.inputSize == 126) {
          final norm126 = SibiNormalizer.slotsTo126(slots);
          r = norm126 == null
              ? null
              : _classifier.predict(norm126, handCount: modelHands.length);
        } else {
          final norm63 = SibiNormalizer.normalize(primaryPts);
          r = norm63 == null ? null : _classifier.predict(norm63);
        }
      }

      final infoTangan = '${modelHands.length} tangan';
      if (r == null) {
        _badgeNotifier.value = _LiveBadgeData(
          label: adaGerakKata ? 'Membaca kata...' : 'Membaca ($infoTangan)...',
        );
        return;
      }

      // Motion Gate Abjad: jika tangan masih bergerak aktif, tunda timer hold-to-type
      if (stepMotion > ambangDiam) {
        if (_kandidat != null && !_sudahDitulis) {
          _kandidatSejak = sekarang;
          _progres = 0;
        }
        _badgeNotifier.value = _LiveBadgeData(
          label: adaGerakKata ? 'Membaca kata...' : r.letter,
          confidence: adaGerakKata ? null : r.confidence,
          progress: 0.0,
        );
        return;
      }

      _stabilkanAbjad(r, sedangGerakKata: adaGerakKata);
      _badgeNotifier.value = _LiveBadgeData(
        label: r.letter,
        confidence: r.confidence,
        progress: _progres,
      );
    } finally {
      _sedangProses = false;
    }
  }

  void _scrollHasilKeBawah() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_hasilScroll.hasClients) {
        _hasilScroll.jumpTo(_hasilScroll.position.maxScrollExtent);
      }
    });
  }

  void _tulisHuruf(String huruf) {
    if (!mounted) return;
    setState(() {
      _hasil += huruf;
      _hurufTerakhir = huruf;
      _sedangMengeja = true;
    });
    _scrollHasilKeBawah();
  }

  void _tulisKata(String kata) {
    if (!mounted) return;
    setState(() {
      if (_hasil.isNotEmpty && !_hasil.endsWith(' ')) {
        _hasil += ' ';
      }
      _hasil += '$kata ';
      _hurufTerakhir = kata;
      _sedangMengeja = false;
    });
    _scrollHasilKeBawah();
  }

  void _tanganHilang() {
    final sekarang = DateTime.now();
    _tanganHilangSejak ??= sekarang;
    final lamaHilang = sekarang.difference(_tanganHilangSejak!).inMilliseconds;

    if (lamaHilang > resetHilangMs) {
      _jzDetector.reset();
      _resetPengenalanAbjad();
      _resetKataBuffer();
      _tanganMasukSejak = null;
      _prevSlots = null;
      _quietFrames = 0;
      _singleHandStreak = 0;
      _lastTwoHandAt = null;
    }

    if (lamaHilang >= autoSpaceMs &&
        _sedangMengeja &&
        _hasil.isNotEmpty &&
        !_hasil.endsWith(' ')) {
      _sedangMengeja = false;
      if (mounted) {
        setState(() => _hasil += ' ');
      }
    }

    tanganTerdeteksi.value = false;
    if (_badgeNotifier.value != null) {
      _badgeNotifier.value = null;
    }
  }

  void _stabilkanAbjad(PredictionResult r, {bool sedangGerakKata = false}) {
    _suara.add(r.confidence >= ambangYakinAbjad ? r.letter : '-');
    if (_suara.length > jendelaAbjad) _suara.removeAt(0);

    final hitung = <String, int>{};
    for (final s in _suara) {
      hitung[s] = (hitung[s] ?? 0) + 1;
    }
    final terbanyak = hitung.entries.reduce((a, b) => a.value >= b.value ? a : b);
    if (terbanyak.key == '-' || terbanyak.value < minSuaraAbjad) {
      _progres = 0;
      return;
    }

    final stabil = terbanyak.key;
    final sekarang = DateTime.now();
    if (stabil != _kandidat) {
      _kandidat = stabil;
      _kandidatSejak = sekarang;
      _sudahDitulis = false;
      _progres = 0;
      return;
    }
    final lama = sekarang.difference(_kandidatSejak!).inMilliseconds;
    _progres = _sudahDitulis ? 1.0 : (lama / tahanAbjadMs).clamp(0.0, 1.0);

    // Buffer Isolation: jika pose tangan benar-benar diam stabil mengarah ke Abjad, kosongkan buffer kata
    if (!_sudahDitulis && !sedangGerakKata && lama >= 350 && _kataBuffer.isNotEmpty) {
      _resetKataBuffer();
    }

    if (!_sudahDitulis && lama >= tahanAbjadMs) {
      _sudahDitulis = true;
      _resetKataBuffer();
      _tulisHuruf(stabil);
    }
  }

  void _simpan() {
    simpanRiwayat(_hasil);
    _info('Disimpan ke Riwayat');
  }

  void _hapus() => setState(() {
        _hasil = '';
        _hurufTerakhir = '-';
        _sedangMengeja = false;
      });

  void _hapusSatu() {
    if (_hasil.isEmpty) return;
    setState(() => _hasil = _hasil.substring(0, _hasil.length - 1));
  }

  @override
  Widget build(BuildContext context) {
    final kosong = _hasil.isEmpty;
    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 6, 16, 4),
          child: _pilihanMode(),
        ),
        Expanded(
          flex: 9,
          child: Padding(
            padding: const EdgeInsets.fromLTRB(22, 4, 22, 10),
            child: _kartuKamera(),
          ),
        ),
        Expanded(
          flex: 10,
          child: _panelHasil(kosong),
        ),
      ],
    );
  }

  Widget _pilihanMode() {
    Widget chip(_ModeDeteksi m, String label) {
      final pilih = _mode == m;
      return Expanded(
        child: GestureDetector(
          onTap: () {
            if (_mode == m) return;
            setState(() => _mode = m);
            _resetPengenalanAbjad();
            _resetKataBuffer();
            _jzDetector.reset();
            _badgeNotifier.value = null;
          },
          child: AnimatedContainer(
            duration: const Duration(milliseconds: 160),
            padding: const EdgeInsets.symmetric(vertical: 7),
            decoration: BoxDecoration(
              color: pilih ? AppColors.teal : Colors.white,
              borderRadius: BorderRadius.circular(14),
              border: Border.all(
                color: pilih ? AppColors.teal : const Color(0xFFD5DEE2),
              ),
            ),
            child: Text(
              label,
              textAlign: TextAlign.center,
              style: TextStyle(
                fontSize: 12.5,
                fontWeight: FontWeight.w700,
                color: pilih ? Colors.white : AppColors.teks,
              ),
            ),
          ),
        ),
      );
    }

    return Row(
      children: [
        chip(_ModeDeteksi.otomatis, 'Otomatis'),
        const SizedBox(width: 8),
        chip(_ModeDeteksi.huruf, 'Huruf (A-Z)'),
        const SizedBox(width: 8),
        chip(_ModeDeteksi.kata, 'Kata Sapaan'),
      ],
    );
  }

  Widget _kartuKamera() {
    return Container(
      decoration: BoxDecoration(
        color: AppColors.tealGelap,
        borderRadius: BorderRadius.circular(28),
      ),
      clipBehavior: Clip.antiAlias,
      child: Stack(
        children: [
          if (_aktif) Positioned.fill(child: _source.buildPreview()),
          if (!_aktif)
            Positioned.fill(
              child: Align(
                alignment: const Alignment(0, -0.18),
                child: Container(
                  width: 88,
                  height: 88,
                  decoration: BoxDecoration(
                    shape: BoxShape.circle,
                    color: Colors.white.withValues(alpha: 0.08),
                  ),
                  child: Icon(
                    Icons.videocam_outlined,
                    size: 42,
                    color: Colors.white.withValues(alpha: 0.45),
                  ),
                ),
              ),
            ),
          if (_aktif)
            Positioned(
              top: 14,
              left: 14,
              child: ValueListenableBuilder<_LiveBadgeData?>(
                valueListenable: _badgeNotifier,
                builder: (_, data, __) {
                  if (data == null) return const SizedBox.shrink();
                  return _lencanaLive(data);
                },
              ),
            ),
          Positioned(
            top: 12,
            right: 12,
            child: Row(
              children: [
                _bulat(_aktif ? Icons.videocam_off_outlined : Icons.videocam_outlined,
                    _aktif ? _berhenti : _mulai),
                const SizedBox(width: 8),
                _bulat(
                  Icons.autorenew_rounded,
                  _gantiKamera,
                ),
              ],
            ),
          ),
          if (!_aktif) _ajakMulai(),
          Positioned(
            left: 12,
            right: 12,
            bottom: 14,
            child: Text(
              _aktif
                  ? 'Tahan pose untuk huruf, atau gerakkan tangan untuk kata sapaan'
                  : 'Posisikan tangan di dalam bingkai',
              textAlign: TextAlign.center,
              style: const TextStyle(color: Colors.white, fontSize: 12.5),
            ),
          ),
        ],
      ),
    );
  }

  Widget _bulat(IconData ikon, VoidCallback onTap) {
    return Material(
      color: Colors.black38,
      shape: const CircleBorder(),
      child: IconButton(
        icon: Icon(ikon, color: Colors.white),
        onPressed: _memulai ? null : onTap,
      ),
    );
  }

  Widget _ajakMulai() {
    return Positioned.fill(
      child: Align(
        alignment: const Alignment(0, 0.85),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            if (_pesanError != null)
              Padding(
                padding: const EdgeInsets.fromLTRB(20, 0, 20, 10),
                child: Text(_pesanError!,
                    textAlign: TextAlign.center,
                    style: const TextStyle(color: Colors.orangeAccent, fontSize: 12)),
              ),
            FilledButton.icon(
              onPressed: _memulai ? null : _mulai,
              icon: _memulai
                  ? const SizedBox(
                      width: 16,
                      height: 16,
                      child: CircularProgressIndicator(strokeWidth: 2))
                  : const Icon(Icons.videocam),
              label: Text(_memulai ? 'Memuat...' : 'Mulai kamera'),
              style: FilledButton.styleFrom(
                backgroundColor: AppColors.teal,
                disabledBackgroundColor: AppColors.teal.withValues(alpha: 0.78),
                disabledForegroundColor: Colors.white,
              ),
            ),
            const SizedBox(height: 28),
          ],
        ),
      ),
    );
  }

  Widget _lencanaLive(_LiveBadgeData data) {
    final confText = data.confidence != null
        ? '  ${(data.confidence! * 100).toStringAsFixed(0)}%'
        : '';
    final awalan = data.confidence == null
        ? ''
        : (data.isWord ? 'Kata: ' : 'Huruf: ');
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: BoxDecoration(
        color: Colors.black54,
        borderRadius: BorderRadius.circular(12),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(
            '$awalan${data.label}$confText',
            style: const TextStyle(
                color: Colors.white, fontSize: 12.5, fontWeight: FontWeight.w700),
          ),
          if (data.confidence != null) ...[
            const SizedBox(height: 4),
            SizedBox(
              width: 96,
              child: LinearProgressIndicator(
                value: data.progress,
                minHeight: 4,
                color: data.isWord ? AppColors.hijau : AppColors.emas,
                backgroundColor: Colors.white24,
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _panelHasil(bool kosong) {
    final ukuranTeks = kosong
        ? 26.0
        : (_hasil.length <= 10 ? 26.0 : (_hasil.length <= 24 ? 22.0 : 19.0));
    return Container(
      width: double.infinity,
      margin: const EdgeInsets.fromLTRB(14, 0, 14, 4),
      padding: const EdgeInsets.fromLTRB(16, 10, 16, 12),
      decoration: BoxDecoration(
        color: AppColors.panel,
        borderRadius: BorderRadius.circular(26),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Center(
            child: Container(
              width: 40,
              height: 4,
              decoration: BoxDecoration(
                color: Colors.black26,
                borderRadius: BorderRadius.circular(2),
              ),
            ),
          ),
          const SizedBox(height: 12),
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              const Flexible(
                child: Text(
                  'HASIL TERJEMAHAN',
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontSize: 12,
                    fontWeight: FontWeight.w700,
                    letterSpacing: 1,
                    color: Color(0xFF4F6B73),
                  ),
                ),
              ),
              const SizedBox(width: 8),
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                decoration: BoxDecoration(
                  color: Colors.white,
                  borderRadius: BorderRadius.circular(16),
                ),
                child: Text(
                  'Terakhir: $_hurufTerakhir',
                  style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w700),
                ),
              ),
            ],
          ),
          const SizedBox(height: 6),
          Expanded(
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Expanded(
                  child: SingleChildScrollView(
                    controller: _hasilScroll,
                    child: Text(
                      kosong ? '...' : _hasil,
                      style: TextStyle(
                        fontSize: ukuranTeks,
                        height: 1.25,
                        fontWeight: FontWeight.w800,
                        color: kosong ? Colors.black26 : AppColors.teks,
                      ),
                    ),
                  ),
                ),
                IconButton(
                  tooltip: 'Hapus satu huruf',
                  visualDensity: VisualDensity.compact,
                  icon: const Icon(Icons.backspace_outlined),
                  onPressed: kosong ? null : _hapusSatu,
                ),
              ],
            ),
          ),
          const SizedBox(height: 8),
          Row(
            children: [
              Expanded(
                child: _tombol(
                    Icons.bookmark_border, 'Simpan', kosong ? null : _simpan,
                    utama: true),
              ),
              const SizedBox(width: 10),
              Expanded(
                  child: _tombol(Icons.delete_outline, 'Hapus', kosong ? null : _hapus)),
            ],
          ),
        ],
      ),
    );
  }

  Widget _tombol(IconData ikon, String label, VoidCallback? onTap,
      {bool utama = false}) {
    final bentuk = RoundedRectangleBorder(borderRadius: BorderRadius.circular(16));
    const padding = EdgeInsets.symmetric(horizontal: 6);
    if (utama) {
      return FilledButton.icon(
        onPressed: onTap,
        icon: Icon(ikon, size: 19),
        label: Text(label),
        style: FilledButton.styleFrom(
          backgroundColor: AppColors.teal,
          minimumSize: const Size(0, 46),
          padding: padding,
          shape: bentuk,
          textStyle: const TextStyle(fontWeight: FontWeight.w700),
        ),
      );
    }
    return OutlinedButton.icon(
      onPressed: onTap,
      icon: Icon(ikon, size: 19),
      label: Text(label),
      style: OutlinedButton.styleFrom(
        backgroundColor: Colors.white,
        foregroundColor: AppColors.teks,
        side: const BorderSide(color: Color(0xFFD5DEE2)),
        minimumSize: const Size(0, 46),
        padding: padding,
        shape: bentuk,
        textStyle: const TextStyle(fontWeight: FontWeight.w700),
      ),
    );
  }
}
