import 'package:flutter/widgets.dart';

class HandSample {
  final List<double> landmarks;
  final String? handedness;

  const HandSample({
    required this.landmarks,
    this.handedness,
  });
}

abstract class HandSource {
  Future<void> start({required bool depan});
  Future<void> stop();
  Future<void> setNumHands(int numHands) async {}
  Size get videoSize;
  Widget buildPreview();
  List<double>? detect();
  List<List<double>> detectMulti() {
    final single = detect();
    return single != null ? [single] : const [];
  }

  List<HandSample> detectMultiWithHandedness() {
    return detectMulti()
        .map((lm) => HandSample(landmarks: lm))
        .toList();
  }
}
