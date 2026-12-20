class TfliteModelRunner {
  bool get isReady => false;
  List<int> get inputShape => const [];
  List<int> get outputShape => const [];

  static bool get isSupportedOnDevice => false;

  Future<void> init(String modelAssetPath, {int threads = 2}) async {
    throw UnsupportedError('TFLite native tidak tersedia di platform ini.');
  }

  List<double>? run2D(List<double> input1D, int outputSize) => null;

  List<double>? run3D(List<List<double>> input2D, int outputSize) => null;

  void close() {}
}
