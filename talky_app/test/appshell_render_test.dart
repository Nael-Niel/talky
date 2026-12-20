import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:talky_app/main.dart';

void main() {
  testWidgets('AppShell & TranslateScreen render cleanly at 360x800', (WidgetTester tester) async {
    tester.view.physicalSize = const Size(360, 800);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);

    await tester.pumpWidget(const MaterialApp(home: AppShell()));
    await tester.pumpAndSettle();

    // Halaman awal tetap Terjemah (kamera berada di tengah navbar)
    expect(find.text('HASIL TERJEMAHAN'), findsOneWidget);
    expect(find.text('Mulai kamera'), findsOneWidget);
    expect(find.text('Salin'), findsNothing);
    expect(find.byIcon(Icons.space_bar), findsNothing);
    expect(find.byIcon(Icons.menu), findsNothing);
    expect(find.byIcon(Icons.photo_camera_rounded), findsOneWidget);

    // Navbar hanya ikon tanpa label teks
    expect(find.text('Panduan'), findsNothing);

    // Pindah ke kiri: Panduan BISINDO
    await tester.tap(find.byIcon(Icons.menu_book_outlined));
    await tester.pumpAndSettle();
    expect(find.text('Panduan BISINDO'), findsOneWidget);
    expect(find.text('Gerak (J, R)'), findsOneWidget);

    // Filter ke Statis terlebih dahulu dan pastikan Z muncul sebagai gambar biasa (tanpa label Gerak)
    await tester.tap(find.text('Statis'));
    await tester.pumpAndSettle();
    await tester.scrollUntilVisible(
      find.text('Z'),
      300,
      scrollable: find.descendant(
        of: find.byType(GridView),
        matching: find.byType(Scrollable),
      ),
    );
    expect(find.text('Z'), findsOneWidget);
    expect(find.text('Gerak'), findsNothing);

    // Filter ke Gerak (J, R) dan pastikan J & R muncul dengan label Gerak
    await tester.ensureVisible(find.text('Gerak (J, R)'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Gerak (J, R)'));
    await tester.pumpAndSettle();
    expect(find.text('J'), findsOneWidget);
    expect(find.text('R'), findsOneWidget);
    expect(find.text('Z'), findsNothing);
    expect(find.text('Gerak'), findsNWidgets(2));

    // Filter ke Kata Sapaan (20) dan pastikan kata ber-GIF (APA, KAMU) muncul tanpa overflow
    await tester.ensureVisible(find.text('Kata Sapaan (20)'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Kata Sapaan (20)'));
    await tester.pumpAndSettle();
    expect(find.text('HALO'), findsOneWidget);
    await tester.scrollUntilVisible(
      find.text('KAMU'),
      300,
      scrollable: find.descendant(
        of: find.byType(GridView),
        matching: find.byType(Scrollable),
      ),
    );
    expect(find.text('KAMU'), findsOneWidget);

    // Pindah ke kanan: Riwayat
    await tester.tap(find.byIcon(Icons.history_rounded));
    await tester.pumpAndSettle();
    expect(find.text('Riwayat'), findsOneWidget);

    // Kembali ke tengah: Terjemah
    await tester.tap(find.byIcon(Icons.photo_camera_outlined));
    await tester.pumpAndSettle();
    expect(find.text('Terjemah'), findsOneWidget);
  });
}
