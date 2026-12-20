import 'package:flutter_test/flutter_test.dart';
import 'package:talky_app/main.dart';

void main() {
  testWidgets('TalkyApp renders splash screen', (WidgetTester tester) async {
    await tester.pumpWidget(const TalkyApp());
    expect(find.text('TALKY'), findsOneWidget);
    await tester.pump(const Duration(seconds: 3));
  });
}
