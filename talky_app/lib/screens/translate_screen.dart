import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../app_state.dart';
import '../app_theme.dart';
import '../hand_source.dart';
import '../hand_source_factory.dart';
import '../hybrid_router.dart';
import '../jz_detector.dart';
import '../kata_classifier.dart';
import '../light_sensor_service.dart';
import '../sibi_classifier.dart';
import '../sibi_normalizer.dart';
import '../sibi_pipeline.dart';

enum _ModeUi { otomatis, huruf, kata }

class TranslateScreen extends StatefulWidget {
  final bool isTabActive;
  @visibleForTesting
  final HandSource? handSourceOverride;
  @visibleForTesting
  final bool skipModelInitForTest;

  const TranslateScreen({
    super.key,
    this.isTabActive = true,
    this.handSourceOverride,
    this.skipModelInitForTest = false,
  });

  @override
  State<TranslateScreen> createState() => _TranslateScreenState();
}

class _TranslateScreenState extends State<TranslateScreen>
    with WidgetsBindingObserver {
  // Sementara untuk pengujian pencahayaan Bab 4 di HP Android.
  // Ubah ke false jika pengujian selesai agar tampilan kembali bersih.
  static const bool tampilkanSensorLux = true;
  // Samakan dengan data latih: true jika 01_collect_data.py & 01_collect_kata.py memakai cv2.flip.
  static const bool cerminUntukModel = true;
  static const Duration _jedaDeteksi = Duration(milliseconds: 16);
  static const HybridRouterConfig _hybridConfig = HybridRouterConfig(
    poseGerakAwal: {'I'},
    graceHilangMs: 350,
    enableSigningZoneRoi: true,
    roiMinX: 0.05,
    roiMaxX: 0.95,
    roiMinY: 0.04,
    roiMaxY: 0.88,
    kataEntryWarmupMs: 120,
    kataEntryWarmupFrames: 2,
    kataMaxSingleStep: 0.16,
    kataMaxSpikeFrames: 2,
    kataMinDurationMs: 360,
    kataExitRequirePriorVote: false,
    kataExitMinFrames: 9,
    kataMinFrames: 11,
    kataJendelaSuara: 2,
    kataMinSuara: 2,
    kataCooldownMs: 1100,
    kataDirectMinWindowRawMotion: 0.13,
    kataDirectMinMovingFrames: 4,
    kataDirectConf: 0.84,
    kataDirectMinMargin: 0.30,
    kataDirectExitConf: 0.88,
    kataDirectExitMinMargin: 0.35,
    kataMaxEntropy: 0.42,
    autoSwitchAbjadConf: 0.90,
    autoSwitchAbjadFrames: 5,
    postKataAbjadGuardMs: 650,
  );

  final SibiClassifier _classifier = SibiClassifier();
  final KataClassifier _kataClassifier = KataClassifier();
  final JzDetector _jzDetector = JzDetector(
    flipX: true,
    enabledLetters: const {'J', 'R'},
  );
  late final SibiPipeline _pipeline = SibiPipeline(
    mlpClassifier: _classifier,
    jzDetector: _jzDetector,
  );
  late final HybridTranslationRouter _router = HybridTranslationRouter(
    config: _hybridConfig,
    initialMode: DetectionMode.kata,
    predictStaticMulti: (features126, {required int handCount}) =>
        _classifier.predictWithHandGate(
      features126,
      handCount: handCount,
      handFilter: true,
      oodGate: true,
    ),
    predictKata: _kataClassifier.predict,
    processDynamicJz: ({
      required List<Landmark3D>? rawLandmarks,
      List<Landmark3D>? modelLandmarks,
      required double frameWidth,
      required double frameHeight,
      double? nowSec,
    }) =>
        _pipeline.processDynamicOnly(
      rawLandmarks: rawLandmarks,
      frameWidth: frameWidth,
      frameHeight: frameHeight,
      nowSec: nowSec,
    ),
    onResetDynamicJz: _jzDetector.reset,
    isDynamicPoseActive: () => _jzDetector.isTrailPoseActive,
  );
  late final HandSource _source =
      widget.handSourceOverride ?? createHandSource();
  Future<void>? _stopFuture;
  final ScrollController _hasilScroll = ScrollController();

  final ValueNotifier<LiveStatusData> _liveData =
      ValueNotifier(LiveStatusData.idle);
  final ValueNotifier<LightSensorReading> _luxReading =
      ValueNotifier(LightSensorReading.empty);
  final ValueNotifier<double?> _frameLuma = ValueNotifier<double?>(null);
  StreamSubscription<double>? _luxSub;
  int _lastLuxUpdateMs = 0;

  int _sesiLoop = 0;
  bool _sedangProses = false;

  bool _aktif = false;
  bool _terjemahAktif = false;
  bool _memulai = false;
  bool _sedangPreload = false;
  bool _sedangGantiKamera = false;
  bool _depan = true;
  _ModeUi _modeUi = _ModeUi.otomatis;
  DetectionMode _subModeAktif = DetectionMode.kata;
  String? _pesanError;

  String _hasil = '';
  String _hurufTerakhir = '-';

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _mulaiSensorLux();
    if (!widget.isTabActive) {
      _luxSub?.pause();
    }
    if (!widget.skipModelInitForTest) {
      unawaited(_preloadModelAwal());
    }
  }

  @override
  void didUpdateWidget(covariant TranslateScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.isTabActive && !widget.isTabActive) {
      _luxSub?.pause();
      if (_aktif || _memulai || _sedangGantiKamera) {
        unawaited(_berhenti());
      } else {
        _sesiLoop++;
        _resetPengenalan();
        tanganTerdeteksi.value = false;
        _liveData.value = LiveStatusData.idle;
      }
    } else if (!oldWidget.isTabActive && widget.isTabActive) {
      _luxSub?.resume();
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.inactive ||
        state == AppLifecycleState.paused ||
        state == AppLifecycleState.detached) {
      if (_aktif || _memulai || _sedangGantiKamera) {
        unawaited(_berhenti());
      }
    }
  }

  void _mulaiSensorLux() {
    if (!tampilkanSensorLux || !LightSensorService.isSupportedPlatform) {
      return;
    }
    _luxSub = LightSensorService.luxStream().listen(
      (lux) {
        if (!mounted) return;
        final nowMs = DateTime.now().millisecondsSinceEpoch;
        final prev = _luxReading.value.lux;
        if (prev != null &&
            (lux - prev).abs() < 1.0 &&
            nowMs - _lastLuxUpdateMs < 300) {
          return;
        }
        _lastLuxUpdateMs = nowMs;
        _luxReading.value = LightSensorReading(lux: lux);
      },
      onError: (Object error) {
        if (!mounted) return;
        if (error is PlatformException && error.code == 'UNAVAILABLE') {
          _luxReading.value = LightSensorReading.notAvailable;
        } else {
          _luxReading.value = LightSensorReading.empty;
        }
      },
    );
  }

  Future<void> _preloadModelAwal() async {
    _sedangPreload = true;
    try {
      await Future.wait([
        _classifier.init(),
        _kataClassifier.init(),
        _source.preload(),
      ]);
    } catch (_) {
      // Diabaikan saat preload latar; _mulai() akan mencoba ulang & melapor jika gagal.
    } finally {
      if (mounted) setState(() => _sedangPreload = false);
    }
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _sesiLoop++;
    _luxSub?.cancel();
    _source.stop();
    _classifier.close();
    _kataClassifier.close();
    _liveData.dispose();
    _luxReading.dispose();
    _frameLuma.dispose();
    _hasilScroll.dispose();
    tanganTerdeteksi.value = false;
    super.dispose();
  }

  void _info(String pesan) {
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text(pesan)));
  }

  String _ringkasError(Object e) {
    var pesan = e.toString().trim();
    const prefixes = ['Error: ', 'Bad state: ', 'Unsupported operation: '];
    for (final p in prefixes) {
      if (pesan.startsWith(p)) {
        pesan = pesan.substring(p.length).trim();
        break;
      }
    }
    return pesan;
  }

  void _scrollHasilKeBawah() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || !_hasilScroll.hasClients) return;
      _hasilScroll.animateTo(
        _hasilScroll.position.maxScrollExtent,
        duration: const Duration(milliseconds: 180),
        curve: Curves.easeOut,
      );
    });
  }

  Future<void> _mulai() async {
    if (!widget.isTabActive || _memulai || _aktif) return;
    setState(() {
      _memulai = true;
      _pesanError = null;
    });
    try {
      if (!widget.skipModelInitForTest) {
        await Future.wait([
          if (!_classifier.isReady) _classifier.init(),
          if (!_kataClassifier.isReady) _kataClassifier.init(),
        ]);
      }
      if (_stopFuture != null) {
        await _stopFuture;
      }
      if (!mounted || !widget.isTabActive) return;
      await _source.setNumHands(2);
      await _source.start(depan: _depan);
      if (!mounted || !widget.isTabActive) {
        await _source.stop();
        return;
      }
      _jzDetector.flipX = _depan;
      _resetPengenalan();
      _liveData.value = LiveStatusData.idle;
      _frameLuma.value = null;
      setState(() {
        _aktif = true;
        _terjemahAktif = false;
      });
      _sesiLoop++;
      _jadwalkanProses();
    } catch (e) {
      if (mounted) {
        setState(() {
          _pesanError = 'Gagal membuka kamera: ${_ringkasError(e)}\n'
              'Pastikan izin kamera diberikan.';
        });
      }
    } finally {
      if (mounted) setState(() => _memulai = false);
    }
  }

  Future<void> _berhenti() async {
    _sesiLoop++;
    _resetPengenalan();
    tanganTerdeteksi.value = false;
    _liveData.value = LiveStatusData.idle;
    _frameLuma.value = null;
    if (mounted && (_aktif || _terjemahAktif)) {
      setState(() {
        _aktif = false;
        _terjemahAktif = false;
      });
    } else {
      _aktif = false;
      _terjemahAktif = false;
    }
    final pendingStop = _stopFuture;
    if (pendingStop != null) {
      await pendingStop;
      return;
    }
    final f = _source.stop();
    _stopFuture = f;
    try {
      await f;
    } finally {
      if (identical(_stopFuture, f)) {
        _stopFuture = null;
      }
    }
  }

  Future<void> _gantiKamera() async {
    if (!widget.isTabActive || !_aktif) {
      _info('Nyalakan kamera dulu');
      return;
    }
    if (_memulai || _sedangGantiKamera) return;

    final depanSebelumnya = _depan;
    final targetDepan = !depanSebelumnya;

    setState(() => _sedangGantiKamera = true);
    _sesiLoop++;
    try {
      await _source.switchCamera(depan: targetDepan);
      if (!mounted || !widget.isTabActive) {
        await _source.stop();
        return;
      }
      _depan = targetDepan;
      _jzDetector.flipX = targetDepan;
      _resetPengenalan();
      _liveData.value = LiveStatusData.idle;
    } catch (e) {
      _depan = depanSebelumnya;
      _jzDetector.flipX = depanSebelumnya;
      if (mounted) {
        _info('Gagal mengganti kamera: ${_ringkasError(e)}');
      }
    } finally {
      if (mounted) {
        setState(() => _sedangGantiKamera = false);
        if (widget.isTabActive && _aktif) _jadwalkanProses();
      }
    }
  }

  void _jadwalkanProses() {
    final sesi = _sesiLoop;
    Future.delayed(_jedaDeteksi, () {
      if (!mounted ||
          !widget.isTabActive ||
          !_aktif ||
          _sedangGantiKamera ||
          sesi != _sesiLoop) {
        return;
      }
      _proses();
      if (mounted &&
          widget.isTabActive &&
          _aktif &&
          !_sedangGantiKamera &&
          sesi == _sesiLoop) {
        _jadwalkanProses();
      }
    });
  }

  void _resetPengenalan() {
    _router.resetAll();
  }

  void _toggleTerjemah() {
    if (!_aktif || _sedangGantiKamera) return;
    _resetPengenalan();
    _liveData.value = LiveStatusData.idle;
    setState(() => _terjemahAktif = !_terjemahAktif);
  }

  void _pilihModeUi(_ModeUi target) {
    if (_modeUi == target) return;
    final nowMs = DateTime.now().millisecondsSinceEpoch;
    switch (target) {
      case _ModeUi.otomatis:
        _router.setMode(
          DetectionMode.kata,
          nowMs: nowMs,
          lockAutoSwitch: false,
        );
      case _ModeUi.huruf:
        _router.setMode(
          DetectionMode.abjad,
          nowMs: nowMs,
          lockAutoSwitch: true,
        );
      case _ModeUi.kata:
        _router.setMode(
          DetectionMode.kata,
          nowMs: nowMs,
          lockAutoSwitch: true,
        );
    }
    _liveData.value = LiveStatusData.idle;
    setState(() {
      _modeUi = target;
      _subModeAktif = _router.mode;
    });
  }

  void _proses() {
    if (!widget.isTabActive || !_aktif || _sedangGantiKamera || _sedangProses) {
      return;
    }
    _sedangProses = true;
    try {
      final mentah = _source.detectMulti();
      final lumaNow = _source.frameLuma;
      final prevLuma = _frameLuma.value;
      if (lumaNow != prevLuma &&
          (lumaNow == null || prevLuma == null || (lumaNow - prevLuma).abs() >= 1.0)) {
        _frameLuma.value = lumaNow;
      }
      final handCount =
          (mentah != null && mentah.length >= 129) ? mentah[0].round() : 0;
      if (!_terjemahAktif) {
        tanganTerdeteksi.value = handCount > 0;
        if (_liveData.value != LiveStatusData.idle) {
          _liveData.value = LiveStatusData.idle;
        }
        return;
      }
      final nowMs = DateTime.now().millisecondsSinceEpoch;
      final videoSize = _source.videoSize;
      final vw = videoSize.width > 0 ? videoSize.width : 480.0;
      final vh = videoSize.height > 0 ? videoSize.height : 360.0;
      final lowLight = isLowLightReading(
        lux: _luxReading.value.lux,
        luma: _frameLuma.value,
      );

      if (mentah == null || handCount <= 0) {
        final step = _router.processFrame(
          hands: const [],
          isNewFrame: true,
          frameWidth: vw,
          frameHeight: vh,
          nowMs: nowMs,
          isLowLight: lowLight,
        );
        _terapkanHasilRouter(step);
        return;
      }

      final isNewFrame = mentah.length >= 130 ? mentah[129] > 0.5 : true;
      final hands = <HybridHandInput>[];
      for (var h = 0; h < handCount && h < 2; h++) {
        final offset = 1 + h * 64;
        final code = mentah[offset];
        final String modelHanded;
        if (code > 0.5) {
          modelHanded = cerminUntukModel ? 'Left' : 'Right';
        } else if (code < -0.5) {
          modelHanded = cerminUntukModel ? 'Right' : 'Left';
        } else {
          modelHanded = '?';
        }

        final rawPts = <Landmark3D>[];
        final modelPts = <Landmark3D>[];
        for (var i = 0; i < 21; i++) {
          final base = offset + 1 + i * 3;
          final x = mentah[base];
          final y = mentah[base + 1];
          final z = mentah[base + 2];
          rawPts.add(Landmark3D(x: x, y: y, z: z));
          modelPts.add(
            Landmark3D(x: cerminUntukModel ? 1 - x : x, y: y, z: z),
          );
        }
        hands.add(HybridHandInput(
          rawLandmarks: rawPts,
          modelLandmarks: modelPts,
          modelHandedness: modelHanded,
        ));
      }

      List<double>? poseMeta5;
      if (mentah.length >= 135 && mentah[132] > 1e-6) {
        poseMeta5 = <double>[
          cerminUntukModel ? 1.0 - mentah[130] : mentah[130],
          mentah[131],
          mentah[132],
          mentah[133],
          cerminUntukModel ? -mentah[134] : mentah[134],
        ];
      }

      final step = _router.processFrame(
        hands: hands,
        isNewFrame: isNewFrame,
        frameWidth: vw,
        frameHeight: vh,
        nowMs: nowMs,
        poseMeta5: poseMeta5,
        isLowLight: lowLight,
      );
      _terapkanHasilRouter(step);
    } finally {
      _sedangProses = false;
    }
  }

  void _terapkanHasilRouter(HybridStepResult step) {
    final status = step.liveStatus;
    tanganTerdeteksi.value = status.hasHand;
    if (!mounted) return;
    _liveData.value = status;
    final subModeBerubah =
        step.modeSwitchedTo != null && _subModeAktif != _router.mode;
    if (step.commit != null || step.autoSpaceAdded || subModeBerubah) {
      setState(() {
        _subModeAktif = _router.mode;
        _hasil = _router.composer.text;
        _hurufTerakhir = _router.composer.lastTokenLabel;
      });
      if (step.commit != null || step.autoSpaceAdded) {
        _scrollHasilKeBawah();
      }
    }
  }

  void _simpan() {
    simpanRiwayat(_hasil);
    _info('Disimpan ke Riwayat');
  }

  void _hapus() {
    _router.composer.clear();
    setState(() {
      _hasil = _router.composer.text;
      _hurufTerakhir = _router.composer.lastTokenLabel;
    });
  }

  void _hapusSatu() {
    if (_hasil.isEmpty) return;
    _router.composer.backspace();
    setState(() => _hasil = _router.composer.text);
  }

  @override
  Widget build(BuildContext context) {
    final kosong = _hasil.isEmpty;
    return CallbackShortcuts(
      bindings: <ShortcutActivator, VoidCallback>{
        const SingleActivator(LogicalKeyboardKey.space): () {
          if (_aktif && !_sedangGantiKamera) {
            _toggleTerjemah();
          }
        },
      },
      child: Focus(
        autofocus: true,
        child: Column(
          children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 6, 16, 4),
              child: _pilihanMode(),
            ),
            Expanded(
              flex: 13,
              child: Padding(
                padding: const EdgeInsets.fromLTRB(14, 4, 14, 10),
                child: _kartuKamera(),
              ),
            ),
            Expanded(
              flex: 8,
              child: _panelHasil(kosong),
            ),
          ],
        ),
      ),
    );
  }

  Widget _pilihanMode() {
    Widget chip(_ModeUi m, String label) {
      final pilih = _modeUi == m;
      return Expanded(
        child: GestureDetector(
          onTap: () => _pilihModeUi(m),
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
        chip(_ModeUi.otomatis, 'Otomatis'),
        const SizedBox(width: 8),
        chip(_ModeUi.huruf, 'Huruf (A-Z)'),
        const SizedBox(width: 8),
        chip(_ModeUi.kata, 'Kata Sapaan'),
      ],
    );
  }

  String _teksPetunjukBawah() {
    if (!_aktif) return 'Posisikan tangan di dalam bingkai';
    if (!_terjemahAktif) {
      return 'Siaga • Tekan "Mulai Terjemah" (atau Spasi) saat siap berisyarat';
    }
    switch (_modeUi) {
      case _ModeUi.huruf:
        return 'Mode Huruf • Tahan pose BISINDO (1–2 tangan) atau gerak J/R';
      case _ModeUi.kata:
        return 'Mode Kata • Gerakkan tangan perlahan untuk menerjemahkan';
      case _ModeUi.otomatis:
        return _subModeAktif == DetectionMode.kata
            ? 'Otomatis (Kata) • Tahan pose huruf sebentar untuk pindah ke Abjad'
            : 'Otomatis (Abjad) • Turunkan tangan ~1,4 dtk untuk balik ke Kata';
    }
  }

  Widget _kartuKamera() {
    final sibuk = _memulai || _sedangGantiKamera;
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
              child: ValueListenableBuilder<LiveStatusData>(
                valueListenable: _liveData,
                builder: (context, data, _) {
                  if (data.phase == HybridPhase.idle) {
                    return const SizedBox.shrink();
                  }
                  return _lencanaLive(data);
                },
              ),
            ),
          Positioned(
            top: 12,
            right: 12,
            child: Row(
              children: [
                _bulat(
                  _aktif ? Icons.videocam_off_outlined : Icons.videocam_outlined,
                  _aktif ? _berhenti : _mulai,
                  nonaktif: sibuk,
                ),
                const SizedBox(width: 8),
                _bulat(
                  Icons.autorenew_rounded,
                  _gantiKamera,
                  nonaktif: sibuk,
                  loading: _sedangGantiKamera,
                ),
              ],
            ),
          ),
          if (tampilkanSensorLux || _aktif)
            Positioned(
              top: 66,
              right: 12,
              child: ValueListenableBuilder<LightSensorReading>(
                valueListenable: _luxReading,
                builder: (context, luxData, _) =>
                    ValueListenableBuilder<double?>(
                  valueListenable: _frameLuma,
                  builder: (context, luma, _) => _lencanaCahaya(luxData, luma),
                ),
              ),
            ),
          if (_aktif)
            Positioned(
              top: 100,
              left: 12,
              right: 12,
              child: ValueListenableBuilder<LightSensorReading>(
                valueListenable: _luxReading,
                builder: (context, luxData, _) =>
                    ValueListenableBuilder<double?>(
                  valueListenable: _frameLuma,
                  builder: (context, luma, _) {
                    if (!isLowLightReading(lux: luxData.lux, luma: luma)) {
                      return const SizedBox.shrink();
                    }
                    return _bannerCahayaRedup();
                  },
                ),
              ),
            ),
          if (!_aktif) _ajakMulai(),
          if (_aktif)
            Positioned(
              left: 12,
              right: 12,
              bottom: 34,
              child: Center(
                child: _tombolKontrolTerjemah(),
              ),
            ),
          Positioned(
            left: 12,
            right: 12,
            bottom: 10,
            child: Text(
              _teksPetunjukBawah(),
              textAlign: TextAlign.center,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              style: const TextStyle(color: Colors.white, fontSize: 11.5),
            ),
          ),
        ],
      ),
    );
  }

  Widget _tombolKontrolTerjemah() {
    return FilledButton.icon(
      onPressed: _sedangGantiKamera ? null : _toggleTerjemah,
      icon: Icon(
        _terjemahAktif ? Icons.pause_rounded : Icons.play_arrow_rounded,
        size: 18,
      ),
      label: Text(_terjemahAktif ? 'Jeda Terjemah' : 'Mulai Terjemah'),
      style: FilledButton.styleFrom(
        backgroundColor: _terjemahAktif
            ? const Color(0xFFD84315)
            : AppColors.teal,
        foregroundColor: Colors.white,
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
        visualDensity: VisualDensity.compact,
      ),
    );
  }

  Widget _bannerCahayaRedup() {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: BoxDecoration(
        color: const Color(0xCC5D3A00),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: const Color(0xFFFFD54F), width: 1),
      ),
      child: const Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(Icons.warning_amber_rounded, size: 15, color: Color(0xFFFFD54F)),
          SizedBox(width: 6),
          Flexible(
            child: Text(
              'Cahaya redup — tambah pencahayaan dari depan',
              style: TextStyle(
                color: Colors.white,
                fontSize: 11,
                fontWeight: FontWeight.w600,
              ),
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ],
      ),
    );
  }

  Widget _lencanaCahaya(LightSensorReading reading, double? luma) {
    final Color iconColor;
    final String teks;
    if (reading.lux != null) {
      final cat = classifyLux(reading.lux!);
      iconColor = cat.color;
      teks = formatLuxLabel(reading.lux!);
    } else if (_aktif && luma != null) {
      final cat = classifyLuma(luma);
      iconColor = cat.color;
      teks = formatLumaLabel(luma);
    } else if (tampilkanSensorLux && reading.unavailable) {
      iconColor = Colors.white70;
      teks = 'Lux: N/A';
    } else {
      return const SizedBox.shrink();
    }
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
      decoration: BoxDecoration(
        color: Colors.black54,
        borderRadius: BorderRadius.circular(12),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(Icons.light_mode_outlined, size: 14, color: iconColor),
          const SizedBox(width: 5),
          Text(
            teks,
            style: const TextStyle(
              color: Colors.white,
              fontSize: 11.5,
              fontWeight: FontWeight.w700,
            ),
          ),
        ],
      ),
    );
  }

  Widget _bulat(
    IconData ikon,
    VoidCallback onTap, {
    bool nonaktif = false,
    bool loading = false,
  }) {
    return Material(
      color: Colors.black38,
      shape: const CircleBorder(),
      child: IconButton(
        icon: loading
            ? const SizedBox(
                width: 18,
                height: 18,
                child: CircularProgressIndicator(
                  strokeWidth: 2,
                  color: Colors.white,
                ),
              )
            : Icon(ikon, color: Colors.white),
        onPressed: nonaktif ? null : onTap,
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
                    style: const TextStyle(
                        color: Colors.orangeAccent, fontSize: 12)),
              ),
            FilledButton.icon(
              onPressed: _memulai ? null : _mulai,
              icon: _memulai
                  ? const SizedBox(
                      width: 16,
                      height: 16,
                      child: CircularProgressIndicator(
                        strokeWidth: 2,
                        color: Colors.white,
                      ),
                    )
                  : const Icon(Icons.videocam),
              label: Text(_memulai ? 'Memuat...' : 'Mulai kamera'),
              style: FilledButton.styleFrom(
                backgroundColor: AppColors.teal,
                disabledBackgroundColor: AppColors.teal.withValues(alpha: 0.78),
                disabledForegroundColor: Colors.white,
              ),
            ),
            if (_sedangPreload && !_memulai) ...[
              const SizedBox(height: 6),
              const Text(
                'Menyiapkan model AI di latar...',
                style: TextStyle(color: Colors.white70, fontSize: 11),
              ),
            ],
            const SizedBox(height: 24),
          ],
        ),
      ),
    );
  }

  Widget _lencanaLive(LiveStatusData data) {
    final String teks;
    final bool isWord = data.phase == HybridPhase.bufferingKata ||
        data.phase == HybridPhase.cooldownKata;
    switch (data.phase) {
      case HybridPhase.warmup:
        teks = data.hint ?? 'Siapkan pose...';
      case HybridPhase.drawingJz:
        if (data.progress >= 1.0 && data.label != null) {
          teks =
              'Huruf: ${data.label}  ${(data.confidence * 100).toStringAsFixed(0)}%';
        } else {
          teks = 'Menggambar ${data.label ?? 'J/R'}...';
        }
      case HybridPhase.cooldownKata:
        teks = 'Kata tercatat • Jeda / turunkan tangan...';
      case HybridPhase.bufferingKata:
        if (data.hint != null) {
          teks = data.hint!;
        } else if (!data.isMoving && data.progress == 0) {
          teks = 'Siap • Gerakkan tangan untuk kata...';
        } else if (data.handCount == 1 && data.bufferCount < 6) {
          teks = 'Mendeteksi gerakan...';
        } else if (data.label != null &&
            data.confidence >= _hybridConfig.kataAmbangTampil) {
          teks =
              'Kata: ${data.label}  ${(data.confidence * 100).toStringAsFixed(0)}%';
        } else {
          teks =
              'Membaca gerakan kata... (${data.bufferCount}/${data.bufferTarget})';
        }
      case HybridPhase.stabilizingAbjad:
        if (data.label != null) {
          teks =
              'Huruf: ${data.label}  ${(data.confidence * 100).toStringAsFixed(0)}%';
        } else if (data.hint != null) {
          teks = data.hint!;
        } else {
          teks = 'Menstabilkan pose...';
        }
      case HybridPhase.idle:
        teks = 'Posisikan tangan...';
    }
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
            teks,
            style: const TextStyle(
                color: Colors.white,
                fontSize: 12.5,
                fontWeight: FontWeight.w700),
          ),
          const SizedBox(height: 4),
          SizedBox(
            width: 140,
            child: LinearProgressIndicator(
              value: data.progress,
              minHeight: 4,
              color: isWord ? AppColors.hijau : AppColors.emas,
              backgroundColor: Colors.white24,
            ),
          ),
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
                padding:
                    const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                decoration: BoxDecoration(
                  color: Colors.white,
                  borderRadius: BorderRadius.circular(16),
                ),
                child: Text(
                  'Terakhir: $_hurufTerakhir',
                  style: const TextStyle(
                      fontSize: 12, fontWeight: FontWeight.w700),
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
                child: _tombol(
                    Icons.delete_outline, 'Hapus', kosong ? null : _hapus),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _tombol(IconData ikon, String label, VoidCallback? onTap,
      {bool utama = false}) {
    final bentuk =
        RoundedRectangleBorder(borderRadius: BorderRadius.circular(16));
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
