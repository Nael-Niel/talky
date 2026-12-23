import 'package:flutter/material.dart';
import 'app_state.dart';
import 'app_theme.dart';
import 'screens/splash_screen.dart';
import 'screens/guide_screen.dart';
import 'screens/history_screen.dart';
import 'screens/translate_screen.dart';

void main() {
  runApp(const TalkyApp());
}

class TalkyApp extends StatelessWidget {
  const TalkyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Talky',
      theme: appTheme(),
       home: const SplashScreen(tujuan: AppShell()),
    );
  }
}

class AppShell extends StatefulWidget {
  const AppShell({super.key});

  @override
  State<AppShell> createState() => _AppShellState();
}

class _AppShellState extends State<AppShell> {
  int _index = 1;
  static const _judul = ['Panduan BISINDO', 'Terjemah', 'Riwayat'];

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        titleSpacing: 16,
        title: Text(_judul[_index]),
        actions: [
          if (_index == 1) const _StatusTangan(),
          const SizedBox(width: 10),
        ],
      ),
      body: IndexedStack(
        index: _index,
        children: [
          const GuideScreen(),
          TranslateScreen(isTabActive: _index == 1),
          const HistoryScreen(),
        ],
      ),
      bottomNavigationBar: _ModernNavBar(
        currentIndex: _index,
        onSelect: (i) => setState(() => _index = i),
      ),
    );
  }
}

class _ModernNavBar extends StatelessWidget {
  final int currentIndex;
  final ValueChanged<int> onSelect;

  const _ModernNavBar({
    required this.currentIndex,
    required this.onSelect,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      color: Colors.white,
      child: SafeArea(
        top: false,
        child: SizedBox(
          height: 76,
          child: Stack(
            clipBehavior: Clip.none,
            children: [
              Positioned(
                left: 0,
                right: 0,
                bottom: 0,
                height: 58,
                child: Container(
                  decoration: BoxDecoration(
                    color: Colors.white,
                    border: const Border(
                      top: BorderSide(color: Color(0xFFE7EFF1)),
                    ),
                    boxShadow: [
                      BoxShadow(
                        color: AppColors.teks.withValues(alpha: 0.06),
                        blurRadius: 16,
                        offset: const Offset(0, -4),
                      ),
                    ],
                  ),
                  child: Row(
                    children: [
                      _NavItem(
                        tooltip: 'Panduan',
                        icon: Icons.menu_book_outlined,
                        selectedIcon: Icons.menu_book_rounded,
                        selected: currentIndex == 0,
                        onTap: () => onSelect(0),
                      ),
                      const SizedBox(width: 82),
                      _NavItem(
                        tooltip: 'Riwayat',
                        icon: Icons.history_rounded,
                        selectedIcon: Icons.history_rounded,
                        selected: currentIndex == 2,
                        onTap: () => onSelect(2),
                      ),
                    ],
                  ),
                ),
              ),
              Positioned(
                top: 0,
                left: 0,
                right: 0,
                child: Center(
                  child: _CenterCameraButton(
                    tooltip: 'Terjemah',
                    selected: currentIndex == 1,
                    onTap: () => onSelect(1),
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

class _NavItem extends StatelessWidget {
  final String tooltip;
  final IconData icon;
  final IconData selectedIcon;
  final bool selected;
  final VoidCallback onTap;

  const _NavItem({
    required this.tooltip,
    required this.icon,
    required this.selectedIcon,
    required this.selected,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return Expanded(
      child: Semantics(
        button: true,
        selected: selected,
        label: tooltip,
        child: Tooltip(
          message: tooltip,
          child: GestureDetector(
            behavior: HitTestBehavior.opaque,
            onTap: onTap,
            child: Stack(
              alignment: Alignment.center,
              children: [
                Positioned(
                  top: 0,
                  child: AnimatedContainer(
                    duration: const Duration(milliseconds: 180),
                    curve: Curves.easeOut,
                    width: selected ? 34 : 0,
                    height: 3.5,
                    decoration: const BoxDecoration(
                      color: Color(0xFF111111),
                      borderRadius: BorderRadius.vertical(
                        bottom: Radius.circular(3),
                      ),
                    ),
                  ),
                ),
                Icon(
                  selected ? selectedIcon : icon,
                  size: 26,
                  color: selected
                      ? const Color(0xFF111111)
                      : const Color(0xFF7A8185),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class _CenterCameraButton extends StatelessWidget {
  final String tooltip;
  final bool selected;
  final VoidCallback onTap;

  const _CenterCameraButton({
    required this.tooltip,
    required this.selected,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      selected: selected,
      label: tooltip,
      child: Tooltip(
        message: tooltip,
        child: GestureDetector(
          behavior: HitTestBehavior.opaque,
          onTap: onTap,
          child: AnimatedContainer(
            duration: const Duration(milliseconds: 180),
            curve: Curves.easeOut,
            width: 62,
            height: 62,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: selected ? const Color(0xFF111111) : Colors.white,
              border: Border.all(
                color: selected ? Colors.white : const Color(0xFF111111),
                width: selected ? 3 : 2,
              ),
              boxShadow: [
                BoxShadow(
                  color: Colors.black.withValues(alpha: selected ? 0.24 : 0.12),
                  blurRadius: 14,
                  offset: const Offset(0, 5),
                ),
              ],
            ),
            child: Icon(
              selected
                  ? Icons.photo_camera_rounded
                  : Icons.photo_camera_outlined,
              size: 27,
              color: selected ? Colors.white : const Color(0xFF111111),
            ),
          ),
        ),
      ),
    );
  }
}

class _StatusTangan extends StatelessWidget {
  const _StatusTangan();

  @override
  Widget build(BuildContext context) {
    return ValueListenableBuilder<bool>(
      valueListenable: tanganTerdeteksi,
      builder: (context, ada, _) {
        return Container(
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
          decoration: BoxDecoration(
            color: AppColors.chip,
            borderRadius: BorderRadius.circular(20),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Container(
                width: 7,
                height: 7,
                decoration: BoxDecoration(
                  color: ada ? AppColors.hijau : Colors.grey,
                  shape: BoxShape.circle,
                ),
              ),
              const SizedBox(width: 5),
              Text(
                ada ? 'Tangan terdeteksi' : 'Tangan tidak terdeteksi',
                style: const TextStyle(
                    fontSize: 11.5,
                    fontWeight: FontWeight.w600,
                    color: AppColors.teks),
              ),
            ],
          ),
        );
      },
    );
  }
}