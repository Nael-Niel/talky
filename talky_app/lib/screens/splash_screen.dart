import 'dart:async';

import 'package:flutter/material.dart';

import '../app_theme.dart';

class SplashScreen extends StatefulWidget {
  /// Halaman yang dibuka setelah splash selesai.
  final Widget tujuan;

  const SplashScreen({super.key, required this.tujuan});

  @override
  State<SplashScreen> createState() => _SplashScreenState();
}

class _SplashScreenState extends State<SplashScreen>
    with TickerProviderStateMixin {
  static const int _lamaMs = 2200; // lama splash sebelum pindah halaman
  static const String _versi = 'Versi 1.0'; // ubah manual bila versi berganti

  late final AnimationController _kontrol = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 800),
  );
  late final Animation<double> _muncul =
      CurvedAnimation(parent: _kontrol, curve: Curves.easeOut);

  late final AnimationController _titikKontrol = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 1100),
  )..repeat();

  Timer? _timer;

  @override
  void initState() {
    super.initState();
    _kontrol.forward();
    _timer = Timer(const Duration(milliseconds: _lamaMs), _lanjut);
  }

  @override
  void dispose() {
    _timer?.cancel();
    _kontrol.dispose();
    _titikKontrol.dispose();
    super.dispose();
  }

  void _lanjut() {
    if (!mounted) return;
    _timer?.cancel();
    Navigator.of(context).pushReplacement(
      PageRouteBuilder(
        pageBuilder: (_, __, ___) => widget.tujuan,
        transitionsBuilder: (_, anim, __, child) =>
            FadeTransition(opacity: anim, child: child),
        transitionDuration: const Duration(milliseconds: 400),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: _lanjut, // ketuk layar untuk melewati splash
        child: Container(
          decoration: const BoxDecoration(
            gradient: LinearGradient(
              begin: Alignment.topCenter,
              end: Alignment.bottomCenter,
              colors: [
                Color(0xFFEAF8F4),
                Color(0xFFE5F4F8),
                Color(0xFFDCEEF7),
              ],
            ),
          ),
          child: Stack(
            children: [
              // Lingkaran dekorasi halus kanan atas & kiri bawah
              Positioned(
                top: -85,
                right: -75,
                child: Container(
                  width: 300,
                  height: 300,
                  decoration: BoxDecoration(
                    shape: BoxShape.circle,
                    color: const Color(0xFFD1EFE6).withValues(alpha: 0.65),
                  ),
                ),
              ),
              Positioned(
                bottom: -75,
                left: -65,
                child: Container(
                  width: 265,
                  height: 265,
                  decoration: BoxDecoration(
                    shape: BoxShape.circle,
                    color: const Color(0xFFC5E3F4).withValues(alpha: 0.72),
                  ),
                ),
              ),
              SafeArea(
                child: FadeTransition(
                  opacity: _muncul,
                  child: Column(
                    children: [
                      Expanded(
                        child: Center(
                          child: Column(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Image.asset(
                                'assets/logo.png',
                                width: 152,
                                height: 152,
                                fit: BoxFit.contain,
                                filterQuality: FilterQuality.high,
                                errorBuilder: (_, __, ___) => const Icon(
                                  Icons.back_hand_outlined,
                                  color: AppColors.teal,
                                  size: 68,
                                ),
                              ),
                              const SizedBox(height: 18),
                              const Text(
                                'TALKY',
                                style: TextStyle(
                                  color: Color(0xFF184D6E),
                                  fontSize: 34,
                                  fontWeight: FontWeight.w800,
                                  letterSpacing: 5.0,
                                ),
                              ),
                              const SizedBox(height: 14),
                              Container(
                                width: 52,
                                height: 3,
                                decoration: BoxDecoration(
                                  color: const Color(0xFF60B9B5),
                                  borderRadius: BorderRadius.circular(2),
                                ),
                              ),
                              const SizedBox(height: 18),
                              const Padding(
                                padding: EdgeInsets.symmetric(horizontal: 40),
                                child: Text(
                                  'Terjemahkan abjad isyarat\nBISINDO\nmenjadi teks',
                                  textAlign: TextAlign.center,
                                  style: TextStyle(
                                    color: Color(0xFF5A747D),
                                    fontSize: 14.5,
                                    fontWeight: FontWeight.w500,
                                    height: 1.55,
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                      AnimatedBuilder(
                        animation: _titikKontrol,
                        builder: (context, _) {
                          final step = (_titikKontrol.value * 3).floor() % 3;
                          return Row(
                            mainAxisSize: MainAxisSize.min,
                            children: List.generate(3, (i) {
                              final aktif = i == step;
                              return AnimatedContainer(
                                duration: const Duration(milliseconds: 200),
                                margin:
                                    const EdgeInsets.symmetric(horizontal: 4),
                                width: 7,
                                height: 7,
                                decoration: BoxDecoration(
                                  shape: BoxShape.circle,
                                  color: aktif
                                      ? const Color(0xFF3DA7AD)
                                      : const Color(0xFFAAD8DC),
                                ),
                              );
                            }),
                          );
                        },
                      ),
                      const SizedBox(height: 18),
                      const Padding(
                        padding: EdgeInsets.only(bottom: 24),
                        child: Text(
                          _versi,
                          style: TextStyle(
                            color: Color(0xFF7B939B),
                            fontSize: 12.5,
                            fontWeight: FontWeight.w500,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}