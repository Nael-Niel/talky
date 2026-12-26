import 'dart:js_interop';
import 'dart:ui_web' as ui_web;

import 'package:flutter/widgets.dart';

import 'hand_source.dart';

@JS('talkyHand')
external _TalkyHand? get _talkyHand;

extension type _TalkyHand._(JSObject _) implements JSObject {
  external JSPromise<JSAny?> init(JSString modelUrl, [JSString? poseModelUrl]);
  external JSPromise<JSAny?> setNumHands(JSNumber numHands);
  external JSPromise<JSAny?> start(JSString facing);
  external JSPromise<JSAny?> switchCamera(JSString facing);
  external void stop();
  external JSFloat32Array? detect();
  external JSFloat32Array? detectMulti();
  external JSString size();
  external JSNumber? luma();
  external JSObject get video;
  external JSObject createViewElement();
  external void ensurePlaying();
}

const _viewType = 'talky-video';
const _modelAssetUrl = 'assets/assets/model/hand_landmarker.task';
const _poseModelAssetUrl = 'assets/assets/model/pose_landmarker_lite.task';
bool _terdaftar = false;

class _WebHandSource implements HandSource {
  Size _ukuran = Size.zero;
  int _previewEpoch = 0;

  @override
  Future<void> preload() async {
    var t = _talkyHand;
    // Tunggu sebentar jika module talky_hand.js masih dimuat browser
    for (var i = 0; i < 16 && t == null; i++) {
      await Future<void>.delayed(const Duration(milliseconds: 250));
      t = _talkyHand;
    }
    if (t == null) return;
    await t.init(_modelAssetUrl.toJS, _poseModelAssetUrl.toJS).toDart;
  }

  @override
  Future<void> start({required bool depan}) async {
    final t = _talkyHand;
    if (t == null) {
      throw StateError(
          'Pustaka MediaPipe belum termuat. Periksa koneksi internet lalu muat ulang halaman.');
    }
    if (!_terdaftar) {
      ui_web.platformViewRegistry.registerViewFactory(
        _viewType,
        (int id) => _talkyHand!.createViewElement(),
      );
      _terdaftar = true;
    }
    _ukuran = Size.zero;
    _previewEpoch++;
    await t.init(_modelAssetUrl.toJS, _poseModelAssetUrl.toJS).toDart;
    await t.start((depan ? 'user' : 'environment').toJS).toDart;
  }

  @override
  Future<void> switchCamera({required bool depan}) async {
    final t = _talkyHand;
    if (t == null) {
      throw StateError('Pustaka MediaPipe belum termuat.');
    }
    _ukuran = Size.zero;
    _previewEpoch++;
    await t.switchCamera((depan ? 'user' : 'environment').toJS).toDart;
  }

  @override
  Future<void> setNumHands(int numHands) async {
    final t = _talkyHand;
    if (t == null) return;
    await t.setNumHands(numHands.toJS).toDart;
  }

  @override
  Future<void> stop() async {
    _talkyHand?.stop();
    _ukuran = Size.zero;
  }

  @override
  Size get videoSize {
    if (_ukuran == Size.zero) {
      final t = _talkyHand;
      if (t != null) {
        final bagian = t.size().toDart.split('x');
        if (bagian.length == 2) {
          final w = double.tryParse(bagian[0]) ?? 0;
          final h = double.tryParse(bagian[1]) ?? 0;
          if (w > 0 && h > 0) _ukuran = Size(w, h);
        }
      }
    }
    return _ukuran;
  }

  @override
  double? get frameLuma => _talkyHand?.luma()?.toDartDouble;

  @override
  Widget buildPreview() => HtmlElementView(
        key: ValueKey<int>(_previewEpoch),
        viewType: _viewType,
        onPlatformViewCreated: (_) {
          _talkyHand?.ensurePlaying();
        },
      );

  @override
  List<double>? detect() {
    final t = _talkyHand;
    if (t == null) return null;
    final arr = t.detect();
    if (arr == null) return null;
    return arr.toDart;
  }

  @override
  List<double>? detectMulti() {
    final t = _talkyHand;
    if (t == null) return null;
    final arr = t.detectMulti();
    if (arr == null) return null;
    return arr.toDart;
  }
}

HandSource createHandSource() => _WebHandSource();
