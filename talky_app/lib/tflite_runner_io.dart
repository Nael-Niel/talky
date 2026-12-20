import 'dart:io';

import 'package:tflite_flutter/tflite_flutter.dart';

class TfliteModelRunner {
  Interpreter? _interpreter;
  List<int> _inputShape = const [];
  List<int> _outputShape = const [];

  bool get isReady => _interpreter != null;
  List<int> get inputShape => _inputShape;
  List<int> get outputShape => _outputShape;

  static bool get isSupportedOnDevice => Platform.isAndroid || Platform.isIOS;

  Future<void> init(String modelAssetPath, {int threads = 2}) async {
    if (_interpreter != null) return;
    final options = InterpreterOptions()..threads = threads;
    final interp = await Interpreter.fromAsset(modelAssetPath, options: options);
    _interpreter = interp;
    _inputShape = List<int>.unmodifiable(interp.getInputTensor(0).shape);
    _outputShape = List<int>.unmodifiable(interp.getOutputTensor(0).shape);
  }

  List<double>? run2D(List<double> input1D, int outputSize) {
    final interp = _interpreter;
    if (interp == null) return null;
    final input = [input1D];
    final output = List<List<double>>.generate(
      1,
      (_) => List<double>.filled(outputSize, 0.0),
    );
    interp.run(input, output);
    return output[0];
  }

  List<double>? run3D(List<List<double>> input2D, int outputSize) {
    final interp = _interpreter;
    if (interp == null) return null;
    final input = [input2D];
    final output = List<List<double>>.generate(
      1,
      (_) => List<double>.filled(outputSize, 0.0),
    );
    interp.run(input, output);
    return output[0];
  }

  void close() {
    _interpreter?.close();
    _interpreter = null;
  }
}
