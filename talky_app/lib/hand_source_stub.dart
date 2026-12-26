import 'package:flutter/widgets.dart';
import 'hand_source.dart';

class _StubHandSource implements HandSource {
  @override
  Future<void> preload() async {}

  @override
  Future<void> start({required bool depan}) async {
    throw UnsupportedError(
        'Kamera di platform ini belum tersedia. Gunakan Chrome untuk sementara.');
  }

  @override
  Future<void> switchCamera({required bool depan}) async {
    throw UnsupportedError(
        'Kamera di platform ini belum tersedia. Gunakan Chrome untuk sementara.');
  }

  @override
  Future<void> setNumHands(int numHands) async {}

  @override
  Future<void> stop() async {}

  @override
  Size get videoSize => Size.zero;

  @override
  double? get frameLuma => null;

  @override
  Widget buildPreview() => const SizedBox.shrink();

  @override
  List<double>? detect() => null;

  @override
  List<double>? detectMulti() => null;
}

HandSource createHandSource() => _StubHandSource();
