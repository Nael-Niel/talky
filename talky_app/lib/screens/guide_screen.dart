import 'package:flutter/material.dart';
import '../app_theme.dart';

class GuideScreen extends StatefulWidget {
  const GuideScreen({super.key});

  @override
  State<GuideScreen> createState() => _GuideScreenState();
}

class _GuideScreenState extends State<GuideScreen> {
  static const List<String> _huruf = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
  ];
  static const Set<String> _gerak = {'J', 'R'};
  static const Set<String> _gif = {'J', 'R'};

  static const List<String> _kata = [
    'HALO',
    'SELAMAT',
    'PAGI',
    'SIANG',
    'SORE',
    'MALAM',
    'TERIMA_KASIH',
    'MAAF',
    'SAYA',
    'TEMAN',
    'TULI',
    'DENGAR',
    'BERANGKAT',
    'APA',
    'SIAPA',
    'KAPAN',
    'DI_MANA',
    'MENGAPA',
    'BAGAIMANA',
    'KAMU',
  ];

  static const Map<String, String> _deskripsi = {
    'J': 'Ujung jari kelingking membentuk pose menggantung, lalu bergerak '
        'melengkung seperti kail ikan (lintasan huruf J).',
    'R': 'Pertemukan ujung jari telunjuk dan ibu jari berulang seperti gerakan '
        'membuka-menutup untuk huruf R.',
    'Z': 'Tekuk pergelangan tangan dengan telapak dan jari-jari rapat mengarah '
        'horizontal ke samping sesuai pose huruf Z.',
    'HALO': 'Lambaikan telapak tangan terbuka di dekat pelipis/samping wajah.',
    'SELAMAT': 'Gerakkan kedua tangan dari dada mengarah maju ke depan.',
    'TERIMA_KASIH': 'Sentuhkan ujung jari ke dagu lalu gerakkan lurus ke depan bawah.',
    'MAAF': 'Kepalkan tangan lalu putar perlahan di depan dada.',
    'SAYA': 'Arahkan jari telunjuk atau telapak tangan menunjuk ke dada sendiri.',
    'PAGI': 'Gerakan isyarat matahari terbit di lengan/depan badan.',
    'SIANG': 'Gerakan isyarat tangan di atas/sekitar kepala (tengah hari).',
    'SORE': 'Gerakan tangan turun perlahan seperti matahari terbenam.',
    'MALAM': 'Silangkan atau turunkan tangan menutup di depan badan.',
    'APA': 'Buka kedua telapak tangan menghadap atas dengan ekspresi bertanya.',
    'SIAPA': 'Sentuh area bibir/dagu dengan telunjuk lalu gerakkan ringan.',
    'KAPAN': 'Sentuhkan jari telunjuk dan putar ringan di sisi jari lainnya.',
    'DI_MANA': 'Ayunkan telunjuk ke kiri dan kanan seperti mencari arah.',
    'MENGAPA': 'Sentuh dahi dengan jari lalu tarik sedikit ke depan.',
    'BAGAIMANA': 'Putar kedua telapak tangan dari menghadap ke dalam menjadi terbuka ke atas.',
    'TEMAN': 'Kaitkan kedua jari telunjuk saling bertautan.',
    'DENGAR': 'Arahkan telunjuk atau tangan ke area telinga.',
    'BERANGKAT': 'Gerakkan tangan maju meninggalkan posisi awal.',
    'TULI': 'Sentuhkan telunjuk ke area telinga lalu ke arah mulut/dagu.',
    'KAMU': 'Arahkan jari telunjuk ke depan menunjuk lawan bicara.',
  };

  int _filter = 0; // 0 = semua huruf, 1 = statis, 2 = gerak (J, R), 3 = kata sapaan
  String _cari = '';

  List<String> get _tampil {
    if (_filter == 3) {
      return _kata.where((k) {
        final label = k.replaceAll('_', ' ');
        return _cari.isEmpty || label.contains(_cari) || k.contains(_cari);
      }).toList();
    }
    return _huruf.where((h) {
      final gerak = _gerak.contains(h);
      if (_filter == 1 && gerak) return false;
      if (_filter == 2 && !gerak) return false;
      return _cari.isEmpty || h.contains(_cari);
    }).toList();
  }

  Widget _gambar(String item, double ukuran, {bool isKata = false}) {
    final isGif = isKata || _gif.contains(item);
    final assetPath = isKata
        ? 'assets/panduan/kata/$item.gif'
        : (isGif ? 'assets/panduan/$item.gif' : 'assets/panduan/$item.jpg');
    final fallbackIcon = isKata
        ? Icons.waving_hand_outlined
        : (isGif ? Icons.gesture : Icons.back_hand_outlined);
    return Image.asset(
      assetPath,
      width: double.infinity,
      height: double.infinity,
      fit: BoxFit.cover,
      errorBuilder: (_, __, ___) => Container(
        color: Colors.white,
        child: Center(
          child: Icon(fallbackIcon, color: AppColors.teal, size: ukuran),
        ),
      ),
    );
  }

  void _buka(String item, {bool isKata = false}) {
    final gerak = isKata || _gerak.contains(item);
    final namaTampil = isKata ? item.replaceAll('_', ' ') : 'Huruf $item';
    final badgeLabel = isKata
        ? (item == 'KAMU' ? 'Kata Sapaan (Panduan)' : 'Kata Sapaan (1D-CNN)')
        : (gerak ? 'Gerak' : 'Statis');
    showModalBottomSheet(
      context: context,
      backgroundColor: AppColors.panel,
      shape: const RoundedRectangleBorder(
          borderRadius: BorderRadius.vertical(top: Radius.circular(28))),
      builder: (_) => SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(24, 20, 24, 24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Container(
                width: isKata ? 186 : 195,
                height: isKata ? 310 : 260,
                clipBehavior: Clip.antiAlias,
                decoration: BoxDecoration(
                  color: Colors.white,
                  borderRadius: BorderRadius.circular(20),
                ),
                child: _gambar(item, 72, isKata: isKata),
              ),
              const SizedBox(height: 16),
              Text(namaTampil,
                  textAlign: TextAlign.center,
                  style: const TextStyle(
                      fontSize: 24,
                      fontWeight: FontWeight.w800,
                      color: AppColors.teks)),
              const SizedBox(height: 6),
              Container(
                padding:
                    const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
                decoration: BoxDecoration(
                  color: Colors.white,
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Text(badgeLabel,
                    style: const TextStyle(
                        fontSize: 12,
                        fontWeight: FontWeight.w700,
                        color: AppColors.teal)),
              ),
              const SizedBox(height: 12),
              Text(
                _deskripsi[item] ?? 'Deskripsi pose menyusul.',
                textAlign: TextAlign.center,
              ),
              if (gerak) ...[
                const SizedBox(height: 8),
                Text(
                  isKata
                      ? (item == 'KAMU'
                          ? 'Peragaan kata sapaan BISINDO (referensi panduan visual).'
                          : 'Peragakan gerakan selama ~1 detik di depan kamera (1 atau 2 tangan) pada halaman Terjemah.')
                      : 'Huruf ini berupa gerakan dinamis dan langsung dikenali secara real-time saat gerakan selesai diperagakan.',
                  textAlign: TextAlign.center,
                  style: const TextStyle(
                      color: AppColors.teal,
                      fontSize: 12.5,
                      fontWeight: FontWeight.w600),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }

  Widget _kartu(String item, {bool isKata = false}) {
    final gerak = !isKata && _gerak.contains(item);
    final label = isKata ? item.replaceAll('_', ' ') : item;
    return GestureDetector(
      behavior: HitTestBehavior.opaque,
      onTap: () => _buka(item, isKata: isKata),
      child: Container(
        clipBehavior: Clip.antiAlias,
        decoration: BoxDecoration(
          color: AppColors.panel,
          borderRadius: BorderRadius.circular(18),
          border: Border.all(color: const Color(0xFFD5E2E6)),
        ),
        child: Column(
          children: [
            Expanded(
              child: SizedBox.expand(
                child: _gambar(item, 36, isKata: isKata),
              ),
            ),
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 7),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  Flexible(
                    child: FittedBox(
                      fit: BoxFit.scaleDown,
                      child: Text(label,
                          maxLines: 1,
                          style: TextStyle(
                              fontSize: isKata ? 13.5 : 17,
                              fontWeight: FontWeight.w800,
                              color: AppColors.teks)),
                    ),
                  ),
                  if (gerak) ...[
                    const SizedBox(width: 5),
                    const Text('Gerak',
                        style: TextStyle(
                            fontSize: 11,
                            fontWeight: FontWeight.w700,
                            color: AppColors.teal)),
                  ],
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _chip(int nilai, String label) {
    final pilih = _filter == nilai;
    return Padding(
      padding: const EdgeInsets.only(right: 8),
      child: ChoiceChip(
        label: Text(label),
        selected: pilih,
        showCheckmark: false,
        onSelected: (_) => setState(() => _filter = nilai),
        selectedColor: AppColors.teal,
        backgroundColor: AppColors.panel,
        side: BorderSide.none,
        shape: const StadiumBorder(),
        labelStyle: TextStyle(
          fontWeight: FontWeight.w700,
          fontSize: 13,
          color: pilih ? Colors.white : AppColors.teks,
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final isKata = _filter == 3;
    final daftar = _tampil;
    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 8, 16, 0),
          child: TextField(
            onChanged: (v) => setState(() => _cari = v.trim().toUpperCase()),
            decoration: InputDecoration(
              hintText: isKata ? 'Cari kata sapaan' : 'Cari huruf',
              prefixIcon: const Icon(Icons.search),
              filled: true,
              fillColor: AppColors.panel,
              contentPadding: EdgeInsets.zero,
              border: OutlineInputBorder(
                borderRadius: BorderRadius.circular(16),
                borderSide: BorderSide.none,
              ),
            ),
          ),
        ),
        const SizedBox(height: 12),
        SizedBox(
          height: 38,
          child: ListView(
            scrollDirection: Axis.horizontal,
            padding: const EdgeInsets.symmetric(horizontal: 16),
            children: [
              _chip(0, 'Semua Huruf'),
              _chip(1, 'Statis'),
              _chip(2, 'Gerak (J, R)'),
              _chip(3, 'Kata Sapaan (${_kata.length})'),
            ],
          ),
        ),
        const SizedBox(height: 8),
        Expanded(
          child: daftar.isEmpty
              ? Center(
                  child: Text(
                      isKata ? 'Kata tidak ditemukan' : 'Huruf tidak ditemukan',
                      style: const TextStyle(color: Colors.black54)))
              : GridView.builder(
                  padding: const EdgeInsets.all(16),
                  itemCount: daftar.length,
                  gridDelegate: SliverGridDelegateWithFixedCrossAxisCount(
                    crossAxisCount: isKata ? 2 : 3,
                    crossAxisSpacing: 12,
                    mainAxisSpacing: 12,
                    childAspectRatio: isKata ? 0.54 : 0.64,
                  ),
                  itemBuilder: (_, i) => _kartu(daftar[i], isKata: isKata),
                ),
        ),
      ],
    );
  }
}
