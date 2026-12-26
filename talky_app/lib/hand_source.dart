import 'package:flutter/widgets.dart';

abstract class HandSource {
  Future<void> preload();
  Future<void> start({required bool depan});
  Future<void> switchCamera({required bool depan});
  Future<void> setNumHands(int numHands);
  Future<void> stop();
  Size get videoSize;
  double? get frameLuma => null;
  Widget buildPreview();
  List<double>? detect();
  List<double>? detectMulti();
}
