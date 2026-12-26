import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:talky_app/hand_source.dart';
import 'package:talky_app/main.dart';
import 'package:talky_app/screens/translate_screen.dart';

class _FakeHandSource extends HandSource {
  int startCalls = 0;
  int stopCalls = 0;
  int detectMultiCalls = 0;
  double? fakeLuma;
  List<double>? fakeMulti;

  @override
  Future<void> preload() async {}

  @override
  Future<void> start({required bool depan}) async {
    startCalls++;
  }

  @override
  Future<void> switchCamera({required bool depan}) async {}

  @override
  Future<void> setNumHands(int numHands) async {}

  @override
  Future<void> stop() async {
    stopCalls++;
  }

  @override
  Size get videoSize => const Size(480, 360);

  @override
  double? get frameLuma => fakeLuma;

  @override
  Widget buildPreview() => const SizedBox.shrink();

  @override
  List<double>? detect() => null;

  @override
  List<double>? detectMulti() {
    detectMultiCalls++;
    return fakeMulti;
  }
}

void main() {
  const lightSensorChannel = MethodChannel('talky/light_sensor');

  setUp(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(lightSensorChannel, (call) async => null);
  });

  tearDown(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(lightSensorChannel, null);
  });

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

    // Kembali ke tengah: Talky
    await tester.tap(find.byIcon(Icons.photo_camera_outlined));
    await tester.pumpAndSettle();
    expect(find.text('Talky'), findsOneWidget);
  });

  testWidgets(
      'TranslateScreen stops camera and detection loop when tab becomes inactive',
      (WidgetTester tester) async {
    tester.view.physicalSize = const Size(360, 800);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);

    final fake = _FakeHandSource();
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: TranslateScreen(
            isTabActive: true,
            handSourceOverride: fake,
            skipModelInitForTest: true,
          ),
        ),
      ),
    );
    await tester.pump();

    await tester.tap(find.text('Mulai kamera'));
    await tester.pump(const Duration(milliseconds: 50));
    expect(fake.startCalls, 1);
    expect(find.text('Mulai kamera'), findsNothing);

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: TranslateScreen(
            isTabActive: false,
            handSourceOverride: fake,
            skipModelInitForTest: true,
          ),
        ),
      ),
    );
    await tester.pump(const Duration(milliseconds: 50));
    expect(fake.stopCalls, greaterThanOrEqualTo(1));
    expect(find.text('Mulai kamera'), findsOneWidget);

    final callsAfterStop = fake.detectMultiCalls;
    await tester.pump(const Duration(milliseconds: 50));
    expect(fake.detectMultiCalls, callsAfterStop);
  });

  testWidgets(
      'TranslateScreen stops camera when app goes to background (paused)',
      (WidgetTester tester) async {
    tester.view.physicalSize = const Size(360, 800);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(() {
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
    });

    final fake = _FakeHandSource();
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: TranslateScreen(
            isTabActive: true,
            handSourceOverride: fake,
            skipModelInitForTest: true,
          ),
        ),
      ),
    );
    await tester.pump();

    await tester.tap(find.text('Mulai kamera'));
    await tester.pump(const Duration(milliseconds: 50));
    expect(fake.startCalls, 1);
    expect(find.text('Mulai kamera'), findsNothing);

    tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
    await tester.pump(const Duration(milliseconds: 50));
    expect(fake.stopCalls, greaterThanOrEqualTo(1));
    expect(find.text('Mulai kamera'), findsOneWidget);
  });

  testWidgets(
      'TranslateScreen starts in Siaga mode, toggles Mulai/Jeda Terjemah, and shows low-light warning',
      (WidgetTester tester) async {
    tester.view.physicalSize = const Size(360, 800);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);

    final fake = _FakeHandSource()..fakeLuma = 30.0;
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: TranslateScreen(
            isTabActive: true,
            handSourceOverride: fake,
            skipModelInitForTest: true,
          ),
        ),
      ),
    );
    await tester.pump();

    await tester.tap(find.text('Mulai kamera'));
    await tester.pump(const Duration(milliseconds: 60));

    // Mulai dalam status Siaga (belum menerjemahkan)
    expect(find.text('Mulai Terjemah'), findsOneWidget);
    expect(find.text('Jeda Terjemah'), findsNothing);
    // Banner peringatan cahaya redup aktif karena luma = 30.0 (< 55)
    expect(find.text('Cahaya redup — tambah pencahayaan dari depan'), findsOneWidget);
    expect(find.text('Luma 30 • Redup'), findsOneWidget);

    // Toggle ke mode Terjemah Aktif
    await tester.tap(find.text('Mulai Terjemah'));
    await tester.pump(const Duration(milliseconds: 60));
    expect(find.text('Jeda Terjemah'), findsOneWidget);

    // Saat cahaya menjadi normal, banner peringatan hilang
    fake.fakeLuma = 135.0;
    await tester.pump(const Duration(milliseconds: 60));
    expect(find.text('Cahaya redup — tambah pencahayaan dari depan'), findsNothing);
    expect(find.text('Luma 135 • Normal'), findsOneWidget);

    // Toggle kembali ke Siaga
    await tester.tap(find.text('Jeda Terjemah'));
    await tester.pump(const Duration(milliseconds: 60));
    expect(find.text('Mulai Terjemah'), findsOneWidget);

    // Matikan kamera agar timer loop 16ms berhenti sebelum test selesai
    await tester.tap(find.byIcon(Icons.videocam_off_outlined));
    await tester.pump(const Duration(milliseconds: 60));
  });
}
