import 'dart:collection';
import 'dart:math' as math;

import 'sibi_classifier.dart';
import 'sibi_normalizer.dart';

typedef PredictStaticFn = PredictionResult? Function(List<double> features63);
typedef PredictStaticMultiFn = PredictionResult? Function(
  List<double> features126, {
  required int handCount,
});
typedef PredictKataFn = PredictionResult? Function(
  List<List<double>> sequence30x132,
);
typedef ProcessDynamicJzFn = PredictionResult? Function({
  required List<Landmark3D>? rawLandmarks,
  List<Landmark3D>? modelLandmarks,
  required double frameWidth,
  required double frameHeight,
  double? nowSec,
});
typedef NormalizeSingleFn = List<double>? Function(List<Landmark3D> landmarks);
typedef NormalizeTwoHandsWithMetaFn = KataFrameWithMeta? Function(
  List<DetectedHand> hands,
);
typedef BuildKataSequenceFn = List<List<double>> Function(
  List<KataFrameWithMeta> frames,
);

enum HybridPhase {
  idle,
  warmup,
  drawingJz,
  stabilizingAbjad,
  bufferingKata,
  cooldownKata,
}

enum CommitKind { abjad, kata }

enum DetectionMode { auto, kata, abjad }

class HybridCommit {
  final CommitKind kind;
  final String token;

  const HybridCommit({required this.kind, required this.token});
}

class LiveStatusData {
  final HybridPhase phase;
  final String? label;
  final String? hint;
  final double confidence;
  final double progress;
  final int bufferCount;
  final int bufferTarget;
  final bool isDynamic;
  final bool hasHand;
  final int handCount;
  final bool isMoving;

  const LiveStatusData({
    this.phase = HybridPhase.idle,
    this.label,
    this.hint,
    this.confidence = 0,
    this.progress = 0,
    this.bufferCount = 0,
    this.bufferTarget = 0,
    this.isDynamic = false,
    this.hasHand = false,
    this.handCount = 0,
    this.isMoving = false,
  });

  static const idle = LiveStatusData();

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other is LiveStatusData &&
            phase == other.phase &&
            label == other.label &&
            hint == other.hint &&
            confidence == other.confidence &&
            progress == other.progress &&
            bufferCount == other.bufferCount &&
            bufferTarget == other.bufferTarget &&
            isDynamic == other.isDynamic &&
            hasHand == other.hasHand &&
            handCount == other.handCount &&
            isMoving == other.isMoving);
  }

  @override
  int get hashCode => Object.hash(
        phase,
        label,
        hint,
        confidence,
        progress,
        bufferCount,
        bufferTarget,
        isDynamic,
        hasHand,
        handCount,
        isMoving,
      );
}

class HybridStepResult {
  final LiveStatusData liveStatus;
  final HybridCommit? commit;
  final bool autoSpaceAdded;
  final DetectionMode? modeSwitchedTo;

  const HybridStepResult({
    required this.liveStatus,
    this.commit,
    this.autoSpaceAdded = false,
    this.modeSwitchedTo,
  });
}

class HybridHandInput {
  final List<Landmark3D> rawLandmarks;
  final List<Landmark3D> modelLandmarks;
  final String modelHandedness;

  const HybridHandInput({
    required this.rawLandmarks,
    required this.modelLandmarks,
    required this.modelHandedness,
  });
}

class HybridRouterConfig {
  final int graceHilangMs;
  final int warmupMs;
  final int warmupMinFrames;
  final int warmupMaxMs;
  final int autoSpaceAbsenceMs;

  // Motion & isolation
  final double abjadStableStepMax;
  final double abjadResetStepHard;
  final int steadyClearKataFrames;

  // Mode switching (Kata <-> Abjad)
  final bool autoSwitchKataToAbjad;
  final double autoSwitchAbjadConf;
  final int autoSwitchAbjadFrames;
  final int autoSwitchSlowLetterFrames;
  final Set<String> autoSwitchSlowLetters;
  final int postKataAbjadGuardMs;
  final int manualKataGraceMs;
  final bool autoReturnAbjadToKata;
  final int autoReturnAbjadAbsenceMs;

  // Signing zone ROI (optional; filters resting/edge hands before routing)
  final bool enableSigningZoneRoi;
  final double roiMinX;
  final double roiMaxX;
  final double roiMinY;
  final double roiMaxY;

  // Sentence segmentation (Kata -> Kata)
  final double kataIdlePreRollStepMax;
  final double kataDirectMinWindowRawMotion;
  final int kataDirectMinMovingFrames;
  final double kataDirectConf;
  final double kataDirectMinMargin;
  final double kataDirectExitConf;
  final double kataDirectExitMinMargin;
  final int kataRepeatGuardMs;
  final double kataMaxEntropy;
  final Set<String> negativeKataLabels;
  final int kataEntryWarmupMs;
  final int kataEntryWarmupFrames;
  final double kataMaxSingleStep;
  final int kataMaxSpikeFrames;
  final int kataMinDurationMs;
  final bool kataExitRequirePriorVote;
  final int kataExitMinFrames;

  // Abjad static stabilization
  final double abjadAmbangYakin;
  final double abjadAmbangTampil;
  final int abjadJendela;
  final int abjadMinSuara;
  final int abjadTahanMs;
  final int abjadTahanPoseGerakMs;
  final int abjadMinFrameNetralReset;
  final Set<String> poseGerakAwal;

  // Kata 1D-CNN stabilization (supports 1-shot resampled gestures >= kataMinFrames)
  final int kataMinFrames;
  final int kataSequenceLen;
  final int kataJendelaSuara;
  final int kataMinSuara;
  final int kataCooldownMs;
  final double kataAmbangTampil;
  final double kata2HandAmbangYakin;
  final double kata2HandMinMargin;
  final double kata2HandMinWindowRawMotion;
  final double kata2HandMinWindowRawMotionRelaxed;
  final double kataMinNormStep;
  final double kata1HandAmbangYakin;
  final double kata1HandMinMargin;
  final double kata1HandMinWindowRawMotion;
  final int kata1HandMinActiveFrames;
  final double kataSettleConfThreshold;
  final double kataSettleMarginThreshold;

  const HybridRouterConfig({
    this.graceHilangMs = 450,
    this.warmupMs = 240,
    this.warmupMinFrames = 3,
    this.warmupMaxMs = 280,
    this.autoSpaceAbsenceMs = 1350,
    this.abjadStableStepMax = 0.014,
    this.abjadResetStepHard = 0.026,
    this.steadyClearKataFrames = 5,
    this.autoSwitchKataToAbjad = true,
    this.autoSwitchAbjadConf = 0.82,
    this.autoSwitchAbjadFrames = 3,
    this.autoSwitchSlowLetterFrames = 8,
    this.autoSwitchSlowLetters = const {'Z'},
    this.postKataAbjadGuardMs = 400,
    this.manualKataGraceMs = 1200,
    this.autoReturnAbjadToKata = true,
    this.autoReturnAbjadAbsenceMs = 1350,
    this.enableSigningZoneRoi = false,
    this.roiMinX = 0.05,
    this.roiMaxX = 0.95,
    this.roiMinY = 0.04,
    this.roiMaxY = 0.88,
    this.kataIdlePreRollStepMax = 0.010,
    this.kataDirectMinWindowRawMotion = 0.05,
    this.kataDirectMinMovingFrames = 3,
    this.kataDirectConf = 0.75,
    this.kataDirectMinMargin = 0.25,
    this.kataDirectExitConf = 0.85,
    this.kataDirectExitMinMargin = 0.30,
    this.kataRepeatGuardMs = 1800,
    this.kataMaxEntropy = 1.0,
    this.negativeKataLabels = const {
      'BUKAN_ISYARAT',
      'TIDAK_ADA_ISYARAT',
      'NONE',
      'IDLE',
      'BACKGROUND',
      'NETRAL',
      'NO_SIGN',
    },
    this.kataEntryWarmupMs = 0,
    this.kataEntryWarmupFrames = 0,
    this.kataMaxSingleStep = 1.0,
    this.kataMaxSpikeFrames = 99,
    this.kataMinDurationMs = 0,
    this.kataExitRequirePriorVote = false,
    this.kataExitMinFrames = 12,
    this.abjadAmbangYakin = 0.78,
    this.abjadAmbangTampil = 0.72,
    this.abjadJendela = 4,
    this.abjadMinSuara = 3,
    this.abjadTahanMs = 550,
    this.abjadTahanPoseGerakMs = 800,
    this.abjadMinFrameNetralReset = 4,
    this.poseGerakAwal = const {'I', 'L'},
    this.kataMinFrames = 8,
    this.kataSequenceLen = 30,
    this.kataJendelaSuara = 3,
    this.kataMinSuara = 2,
    this.kataCooldownMs = 900,
    this.kataAmbangTampil = 0.65,
    this.kata2HandAmbangYakin = 0.74,
    this.kata2HandMinMargin = 0.20,
    this.kata2HandMinWindowRawMotion = 0.08,
    this.kata2HandMinWindowRawMotionRelaxed = 0.06,
    this.kataMinNormStep = 0.0040,
    this.kata1HandAmbangYakin = 0.76,
    this.kata1HandMinMargin = 0.22,
    this.kata1HandMinWindowRawMotion = 0.09,
    this.kata1HandMinActiveFrames = 4,
    this.kataSettleConfThreshold = 0.78,
    this.kataSettleMarginThreshold = 0.22,
  });
}

/// Composes unified sentence text from mixed Kata (word) and Abjad (letter) commits.
class SmartTextComposer {
  String _text = '';
  String _lastTokenLabel = '-';
  CommitKind? _lastCommitKind;
  bool _pendingAutoSpace = false;

  String get text => _text;
  String get lastTokenLabel => _lastTokenLabel;
  bool get isEmpty => _text.isEmpty;
  bool get pendingAutoSpace => _pendingAutoSpace;

  static String formatWordLabel(String rawLabel) =>
      rawLabel.replaceAll('_', ' ').trim();

  void appendCommit(HybridCommit commit) {
    if (commit.kind == CommitKind.kata) {
      final cleaned = formatWordLabel(commit.token);
      if (cleaned.isEmpty) return;
      if (_text.isNotEmpty && !_text.endsWith(' ')) {
        _text = '$_text ';
      }
      _text = '$_text$cleaned ';
      _lastTokenLabel = cleaned;
      _lastCommitKind = CommitKind.kata;
      _pendingAutoSpace = false;
    } else {
      final letter = commit.token;
      _text = '$_text$letter';
      _lastTokenLabel = letter;
      _lastCommitKind = CommitKind.abjad;
      _pendingAutoSpace = true;
    }
  }

  /// Inserts an automatic space once after spelling stops and hand exits frame.
  bool applyAutoSpaceIfNeeded() {
    if (!_pendingAutoSpace ||
        _lastCommitKind != CommitKind.abjad ||
        _text.isEmpty ||
        _text.endsWith(' ')) {
      _pendingAutoSpace = false;
      return false;
    }
    _text = '$_text ';
    _pendingAutoSpace = false;
    return true;
  }

  void addSpace() {
    if (_text.isNotEmpty && !_text.endsWith(' ')) {
      _text = '$_text ';
    }
    _pendingAutoSpace = false;
  }

  void backspace() {
    if (_text.isEmpty) return;
    _text = _text.substring(0, _text.length - 1);
    if (_text.isEmpty || _text.endsWith(' ')) {
      _pendingAutoSpace = false;
    }
  }

  void clear() {
    _text = '';
    _lastTokenLabel = '-';
    _lastCommitKind = null;
    _pendingAutoSpace = false;
  }
}

/// Computes top1 - top2 probability margin from a [PredictionResult].
double computePredictionMargin(PredictionResult result) {
  if (result.top3.length >= 2) {
    return result.top3[0].value - result.top3[1].value;
  }
  if (result.top3.length == 1) {
    return result.top3[0].value;
  }
  return result.confidence;
}

/// Average 2D displacement across wrist + 5 fingertips plus hand-scale delta (forward Z motion)
/// in raw [0..1] coords.
double computeKeypointStepMotion(
  List<Landmark3D> prev,
  List<Landmark3D> curr,
) {
  const keyIndices = [0, 4, 8, 12, 16, 20];
  if (prev.length < 21 || curr.length < 21) return 0;
  var sum = 0.0;
  var prevSpan = 0.0;
  var currSpan = 0.0;
  for (final idx in keyIndices) {
    final dx = curr[idx].x - prev[idx].x;
    final dy = curr[idx].y - prev[idx].y;
    sum += math.sqrt(dx * dx + dy * dy);
    if (idx != 0) {
      final pdx = prev[idx].x - prev[0].x;
      final pdy = prev[idx].y - prev[0].y;
      final pDist = math.sqrt(pdx * pdx + pdy * pdy);
      if (pDist > prevSpan) prevSpan = pDist;

      final cdx = curr[idx].x - curr[0].x;
      final cdy = curr[idx].y - curr[0].y;
      final cDist = math.sqrt(cdx * cdx + cdy * cdy);
      if (cDist > currSpan) currSpan = cDist;
    }
  }
  final mean2dStep = sum / keyIndices.length;
  final scaleStep = (currSpan - prevSpan).abs() * 0.85;
  return math.max(mean2dStep, scaleStep);
}

/// Mean L1 step across active 126-D normalized hand features in a sequence.
double computeKataWindowNormStep(List<List<double>> sequence) {
  if (sequence.length < 2) return 0;
  var total = 0.0;
  var pairCount = 0;
  for (var t = 1; t < sequence.length; t++) {
    final prev = sequence[t - 1];
    final curr = sequence[t];
    final leftPrevActive = _slotActive(prev, 0);
    final leftCurrActive = _slotActive(curr, 0);
    final rightPrevActive = _slotActive(prev, 63);
    final rightCurrActive = _slotActive(curr, 63);

    var frameDiff = 0.0;
    var activeDims = 0;
    if (leftPrevActive && leftCurrActive) {
      for (var i = 0; i < 63; i++) {
        frameDiff += (curr[i] - prev[i]).abs();
      }
      activeDims += 63;
    }
    if (rightPrevActive && rightCurrActive) {
      for (var i = 63; i < 126; i++) {
        frameDiff += (curr[i] - prev[i]).abs();
      }
      activeDims += 63;
    }
    if (activeDims > 0) {
      total += frameDiff / activeDims;
      pairCount++;
    }
  }
  if (pairCount == 0) return 0;
  return total / pairCount;
}

/// Uniformly resamples a sequence of [14..30] frames into exact [targetLen] (30) frames,
/// matching the training extraction convention (`round(linspace(0, n - 1, 30))`).
List<T> resampleKataSequence<T>(
  List<T> frames, {
  int targetLen = 30,
}) {
  if (frames.isEmpty) return const [];
  if (frames.length == targetLen) return List<T>.of(frames, growable: false);
  final maxIdx = frames.length - 1;
  return List<T>.generate(targetLen, (t) {
    final idx = ((t * maxIdx) / (targetLen - 1)).round().clamp(0, maxIdx);
    return frames[idx];
  }, growable: false);
}

bool _slotActive(List<double> v, int offset) {
  for (var i = offset; i < offset + 63; i++) {
    if (v[i].abs() > 1e-6) return true;
  }
  return false;
}

/// Hybrid Auto-Router coordinating Entry Warm-up, Motion Gating, Dynamic J/Z,
/// Static Abjad stabilization, 1/2-hand Kata recognition, and Smart Text Composition.
class HybridTranslationRouter {
  final HybridRouterConfig config;
  final SmartTextComposer composer;
  final PredictStaticFn? _predictStatic;
  final PredictStaticMultiFn? _predictStaticMulti;
  final PredictKataFn _predictKata;
  final ProcessDynamicJzFn _processDynamicJz;
  final void Function()? _onResetDynamicJz;
  final bool Function()? _isDynamicPoseActive;
  final NormalizeSingleFn _normalizeSingle;
  final NormalizeTwoHandsWithMetaFn _normalizeTwoHandsWithMeta;
  final BuildKataSequenceFn _buildKataSequence;

  // Hand absence & entry warm-up state
  List<double>? _currentPoseMeta5;
  bool _needsWarmup = true;
  int? _handEntryMs;
  int? _lastHandSeenMs;
  int? _absentSinceMs;
  int? _warmupStartMs;
  int _warmupFrames = 0;

  // Motion tracking across consecutive unique frames
  List<List<Landmark3D>> _prevRawHands = const [];
  double _smoothedStepMotion = 0;
  int _steadyFrames = 0;

  // Static Abjad stabilization state
  final Queue<String?> _abjadVotes = Queue<String?>();
  int? _lastAbjadHandCount;
  String? _candidateLetter;
  int? _candidateFirstSeenMs;
  String? _holdingLetter;
  int? _holdStartMs;
  String? _lockedLetterNeedsReset;
  int _neutralResetFrames = 0;

  // Kata buffer & voting state
  final List<KataFrameWithMeta> _kataBuffer = [];
  final List<double> _kataMotionBuffer = [];
  final List<int> _kataHandCountBuffer = [];
  final Queue<String?> _kataVotes = Queue<String?>();
  int _kataCooldownUntilMs = 0;
  String? _lastCommittedKata;
  int _lastCommittedKataMs = 0;
  int _kataEntryFrames = 0;
  int? _kataWindowStartMs;
  int _kataSpikeCount = 0;
  bool _isLowLight = false;

  // Mode state
  DetectionMode _mode;
  bool _lockAutoSwitch = false;
  bool _seenHandInAbjad = false;
  int _abjadSwitchStreak = 0;
  String? _abjadSwitchLetter;
  int? _abjadSwitchStartMs;
  int _autoSwitchBlockedUntilMs = 0;

  LiveStatusData _lastStatus = LiveStatusData.idle;

  HybridTranslationRouter({
    this.config = const HybridRouterConfig(),
    DetectionMode initialMode = DetectionMode.auto,
    SmartTextComposer? composer,
    PredictStaticFn? predictStatic,
    PredictStaticMultiFn? predictStaticMulti,
    required PredictKataFn predictKata,
    required ProcessDynamicJzFn processDynamicJz,
    void Function()? onResetDynamicJz,
    bool Function()? isDynamicPoseActive,
    NormalizeSingleFn normalizeSingle = SibiNormalizer.normalize,
    NormalizeTwoHandsWithMetaFn normalizeTwoHandsWithMeta =
        SibiNormalizer.normalizeTwoHandsWithMeta,
    BuildKataSequenceFn buildKataSequence =
        SibiNormalizer.buildKataSequenceFeatures,
  })  : _mode = initialMode,
        composer = composer ?? SmartTextComposer(),
        _predictStatic = predictStatic,
        _predictStaticMulti = predictStaticMulti,
        _predictKata = predictKata,
        _processDynamicJz = processDynamicJz,
        _onResetDynamicJz = onResetDynamicJz,
        _isDynamicPoseActive = isDynamicPoseActive,
        _normalizeSingle = normalizeSingle,
        _normalizeTwoHandsWithMeta = normalizeTwoHandsWithMeta,
        _buildKataSequence = buildKataSequence;

  DetectionMode get mode => _mode;
  bool get isAutoSwitchLocked => _lockAutoSwitch;
  LiveStatusData get lastStatus => _lastStatus;
  int get kataBufferLength => _kataBuffer.length;
  bool get isInWarmup => _needsWarmup;

  void setMode(
    DetectionMode newMode, {
    int? nowMs,
    bool lockAutoSwitch = false,
  }) {
    if (_mode == newMode && _lockAutoSwitch == lockAutoSwitch) return;
    _mode = newMode;
    _lockAutoSwitch = lockAutoSwitch;
    _seenHandInAbjad = false;
    _handEntryMs = null;
    _resetAbjadSwitchStreak();
    _resetAbjadState(clearTwinGuard: true);
    _resetKataState(clearCooldown: true);
    _clearDynamicJz(nowMs: nowMs);
    if (newMode == DetectionMode.kata && !lockAutoSwitch) {
      final t = nowMs ?? DateTime.now().millisecondsSinceEpoch;
      _autoSwitchBlockedUntilMs = t + config.manualKataGraceMs;
    } else {
      _autoSwitchBlockedUntilMs = 0;
    }
    _lastStatus = LiveStatusData.idle;
  }

  void _resetAbjadSwitchStreak() {
    _abjadSwitchStreak = 0;
    _abjadSwitchLetter = null;
    _abjadSwitchStartMs = null;
  }

  int _kataActiveMotionCount() {
    var active = 0;
    for (final m in _kataMotionBuffer) {
      if (m > config.abjadStableStepMax) active++;
    }
    return active;
  }

  void resetAll() {
    _needsWarmup = true;
    _handEntryMs = null;
    _lastHandSeenMs = null;
    _absentSinceMs = null;
    _warmupStartMs = null;
    _warmupFrames = 0;
    _prevRawHands = const [];
    _smoothedStepMotion = 0;
    _steadyFrames = 0;
    _seenHandInAbjad = false;
    _resetAbjadSwitchStreak();
    _resetAbjadState(clearTwinGuard: true);
    _resetKataState(clearCooldown: true);
    _clearDynamicJz();
    _lastStatus = LiveStatusData.idle;
  }

  void _resetAbjadState({bool clearTwinGuard = false}) {
    _abjadVotes.clear();
    _lastAbjadHandCount = null;
    _candidateLetter = null;
    _candidateFirstSeenMs = null;
    _holdingLetter = null;
    _holdStartMs = null;
    if (clearTwinGuard) {
      _lockedLetterNeedsReset = null;
      _neutralResetFrames = 0;
    }
  }

  void _resetKataState({bool clearCooldown = false}) {
    _kataBuffer.clear();
    _kataMotionBuffer.clear();
    _kataHandCountBuffer.clear();
    _kataVotes.clear();
    _kataWindowStartMs = null;
    _kataSpikeCount = 0;
    if (clearCooldown) {
      _kataEntryFrames = 0;
      _kataCooldownUntilMs = 0;
      _lastCommittedKata = null;
      _lastCommittedKataMs = 0;
    }
  }

  void _clearDynamicJz({double frameWidth = 1.0, double frameHeight = 1.0, int? nowMs}) {
    _onResetDynamicJz?.call();
    _processDynamicJz(
      rawLandmarks: null,
      modelLandmarks: null,
      frameWidth: frameWidth,
      frameHeight: frameHeight,
      nowSec: nowMs != null ? nowMs / 1000.0 : null,
    );
  }

  bool _isHandInSigningZone(HybridHandInput hand) {
    if (!config.enableSigningZoneRoi) return true;
    if (hand.rawLandmarks.length < 10) return false;
    final palmX = 0.5 * (hand.rawLandmarks[0].x + hand.rawLandmarks[9].x);
    final palmY = 0.5 * (hand.rawLandmarks[0].y + hand.rawLandmarks[9].y);
    return palmX >= config.roiMinX &&
        palmX <= config.roiMaxX &&
        palmY >= config.roiMinY &&
        palmY <= config.roiMaxY;
  }

  bool _isNegativeKataPrediction(PredictionResult? pred) {
    if (pred == null) return false;
    return config.negativeKataLabels.contains(pred.letter.trim().toUpperCase());
  }

  bool _passesKataEntropy(PredictionResult pred) {
    final entropy = pred.normalizedEntropy;
    if (entropy == null) return true;
    return entropy <= config.kataMaxEntropy;
  }

  bool _passesKataOod(PredictionResult? pred) {
    return pred != null && pred.rejectReason == null;
  }

  HybridStepResult processFrame({
    required List<HybridHandInput> hands,
    required bool isNewFrame,
    required double frameWidth,
    required double frameHeight,
    required int nowMs,
    List<double>? poseMeta5,
    bool isLowLight = false,
  }) {
    _currentPoseMeta5 = poseMeta5;
    _isLowLight = isLowLight;
    final activeHands = config.enableSigningZoneRoi
        ? hands.where(_isHandInSigningZone).toList(growable: false)
        : hands;
    if (activeHands.isEmpty) {
      return _handleNoHands(
        nowMs: nowMs,
        frameWidth: frameWidth,
        frameHeight: frameHeight,
      );
    }

    _absentSinceMs = null;
    _handEntryMs ??= nowMs;
    _lastHandSeenMs = nowMs;
    if (_mode == DetectionMode.abjad) {
      _seenHandInAbjad = true;
    }

    if (!isNewFrame) {
      return HybridStepResult(liveStatus: _lastStatus);
    }

    // 1. Entry warm-up guard after hand absence > graceHilangMs.
    //    In Mode Kata, skip blocking warm-up so frame #1 of a quick gesture (e.g. HALO)
    //    is buffered immediately; Abjad auto-switch still respects warmupMs via _handEntryMs.
    if (_needsWarmup && _mode != DetectionMode.kata) {
      _warmupStartMs ??= nowMs;
      _warmupFrames++;
      _prevRawHands =
          activeHands.map((h) => h.rawLandmarks).toList(growable: false);
      _smoothedStepMotion = 0;

      final elapsed = nowMs - _warmupStartMs!;
      final doneByTimeAndFrames =
          elapsed >= config.warmupMs && _warmupFrames >= config.warmupMinFrames;
      final doneByHardTimeout =
          elapsed >= config.warmupMaxMs && _warmupFrames >= 2;
      if (!doneByTimeAndFrames && !doneByHardTimeout) {
        _lastStatus = LiveStatusData(
          phase: HybridPhase.warmup,
          hasHand: true,
          handCount: activeHands.length,
          progress: 0,
        );
        return HybridStepResult(liveStatus: _lastStatus);
      }

      _needsWarmup = false;
      _warmupStartMs = null;
      _warmupFrames = 0;
    } else if (_needsWarmup && _mode == DetectionMode.kata) {
      _needsWarmup = false;
      _warmupStartMs = null;
      _warmupFrames = 0;
    }

    // 2. Inter-frame motion velocity across raw landmarks
    final rawStep = _computeHandsStepMotion(activeHands);
    _prevRawHands =
        activeHands.map((h) => h.rawLandmarks).toList(growable: false);
    _smoothedStepMotion = 0.55 * rawStep + 0.45 * _smoothedStepMotion;

    final isHardMoving = rawStep > config.abjadResetStepHard ||
        rawStep > config.abjadStableStepMax * 1.15;
    final isHandSteady =
        !isHardMoving && _smoothedStepMotion <= config.abjadStableStepMax;

    if (isHandSteady) {
      _steadyFrames++;
    } else {
      _steadyFrames = 0;
    }

    // 3. Route by hand count & motion (supports 1-2 hand BISINDO Abjad + 1-2 hand Kata)
    if (activeHands.length >= 2) {
      return _processTwoHands(
        hands: activeHands.sublist(0, 2),
        rawStep: rawStep,
        isHandSteady: isHandSteady,
        frameWidth: frameWidth,
        frameHeight: frameHeight,
        nowMs: nowMs,
      );
    }

    return _processSingleHand(
      hand: activeHands.first,
      rawStep: rawStep,
      isHandSteady: isHandSteady,
      frameWidth: frameWidth,
      frameHeight: frameHeight,
      nowMs: nowMs,
    );
  }

  HybridStepResult _handleNoHands({
    required int nowMs,
    required double frameWidth,
    required double frameHeight,
  }) {
    final isFirstAbsentFrame = _absentSinceMs == null;
    _absentSinceMs ??= _lastHandSeenMs ?? nowMs;
    final absentDuration = nowMs - _absentSinceMs!;

    // If user just finished a crisp quick Kata gesture (e.g. HALO in 12-15 frames)
    // and lowered their hand, evaluate a strict 1-shot exit-flush before wiping buffer.
    if (isFirstAbsentFrame &&
        _mode == DetectionMode.kata &&
        nowMs >= _kataCooldownUntilMs &&
        _kataBuffer.length >= config.kataExitMinFrames) {
      final exitCommit = _tryCommitKataOnHandExit(nowMs: nowMs);
      if (exitCommit != null) return exitCommit;
    }

    var autoSpaceAdded = false;
    if (absentDuration >= config.autoSpaceAbsenceMs) {
      autoSpaceAdded = composer.applyAutoSpaceIfNeeded();
    }

    DetectionMode? switchedTo;
    if (_mode == DetectionMode.abjad &&
        !_lockAutoSwitch &&
        _seenHandInAbjad &&
        config.autoReturnAbjadToKata &&
        absentDuration >= config.autoReturnAbjadAbsenceMs) {
      _mode = DetectionMode.kata;
      _seenHandInAbjad = false;
      _autoSwitchBlockedUntilMs = 0;
      switchedTo = DetectionMode.kata;
    }

    if (absentDuration >= config.graceHilangMs) {
      _needsWarmup = true;
      _handEntryMs = null;
      _warmupStartMs = null;
      _warmupFrames = 0;
      _prevRawHands = const [];
      _smoothedStepMotion = 0;
      _steadyFrames = 0;
      _resetAbjadSwitchStreak();
      _resetAbjadState(clearTwinGuard: true);
      // Early-release Kata cooldown & repeat guard when user lowers hands out of frame
      // so the next word in a sentence starts immediately and cleanly.
      _resetKataState(clearCooldown: true);
      _clearDynamicJz(
        frameWidth: frameWidth,
        frameHeight: frameHeight,
        nowMs: nowMs,
      );
      _lastStatus = LiveStatusData.idle;
      return HybridStepResult(
        liveStatus: _lastStatus,
        autoSpaceAdded: autoSpaceAdded,
        modeSwitchedTo: switchedTo,
      );
    }

    // Within brief grace window: keep pipeline/status intact cleanly
    return HybridStepResult(
      liveStatus: _lastStatus,
      autoSpaceAdded: autoSpaceAdded,
      modeSwitchedTo: switchedTo,
    );
  }

  double _computeHandsStepMotion(List<HybridHandInput> hands) {
    if (_prevRawHands.isEmpty) return 0;
    final count = math.min(hands.length, _prevRawHands.length);
    var maxStep = 0.0;
    for (var i = 0; i < count; i++) {
      final step = computeKeypointStepMotion(
        _prevRawHands[i],
        hands[i].rawLandmarks,
      );
      if (step > maxStep) maxStep = step;
    }
    return maxStep;
  }

  HybridStepResult _processTwoHands({
    required List<HybridHandInput> hands,
    required double rawStep,
    required bool isHandSteady,
    required double frameWidth,
    required double frameHeight,
    required int nowMs,
  }) {
    // Dynamic J/R/Z is strictly 1-hand; always clear its trail on 2 hands.
    _clearDynamicJz(
      frameWidth: frameWidth,
      frameHeight: frameHeight,
      nowMs: nowMs,
    );

    final modelDetected = hands
        .map((h) => DetectedHand(
              handedness: h.modelHandedness,
              landmarks: h.modelLandmarks,
            ))
        .toList(growable: false);

    // Explicit Abjad mode: Kata pipeline is 100% disabled.
    if (_mode == DetectionMode.abjad) {
      _resetKataState();
      if (isHandSteady) {
        return _runStaticAbjadPipeline(
          modelHands: modelDetected,
          handCount: 2,
          nowMs: nowMs,
        );
      }
      _resetAbjadState();
      _markNeutralMovement();
      _lastStatus = LiveStatusData(
        phase: HybridPhase.stabilizingAbjad,
        hasHand: true,
        handCount: 2,
        isMoving: true,
      );
      return HybridStepResult(liveStatus: _lastStatus);
    }

    // Explicit Kata mode: exact 1:1 mirror of kata/04_test_realtime_kata.py
    // + instant auto-switch to Abjad on valid steady Abjad pose.
    if (_mode == DetectionMode.kata) {
      return _runDirectKataRealtime(
        modelHands: modelDetected,
        rawStep: rawStep,
        isHandSteady: isHandSteady,
        nowMs: nowMs,
        handCount: 2,
      );
    }

    // Auto Hybrid mode (BISINDO 2-hand Abjad + 138-D Kata)
    if (_predictStaticMulti != null) {
      if (isHandSteady) {
        if (_steadyFrames <= 2 &&
            nowMs >= _kataCooldownUntilMs &&
            _kataBuffer.length >= config.kataMinFrames &&
            _holdingLetter == null) {
          final settleStep = _tryCommitKataOnSettle(
            modelHands: modelDetected,
            rawStep: rawStep,
            nowMs: nowMs,
            handCount: 2,
          );
          if (settleStep != null) return settleStep;
        }
        if (_steadyFrames >= config.steadyClearKataFrames) {
          _resetKataState();
        }
        return _runStaticAbjadPipeline(
          modelHands: modelDetected,
          handCount: 2,
          nowMs: nowMs,
        );
      }

      _resetAbjadState();
      _markNeutralMovement();
      return _runKataPipeline(
        modelHands: modelDetected,
        rawStep: rawStep,
        isMoving: true,
        nowMs: nowMs,
        handCount: 2,
      );
    }

    // Legacy 1-hand static Abjad mode: 2 hands strictly routed to Kata.
    _resetAbjadState(clearTwinGuard: true);
    return _runKataPipeline(
      modelHands: modelDetected,
      rawStep: rawStep,
      isMoving: !isHandSteady,
      nowMs: nowMs,
      handCount: 2,
    );
  }

  HybridStepResult _processSingleHand({
    required HybridHandInput hand,
    required double rawStep,
    required bool isHandSteady,
    required double frameWidth,
    required double frameHeight,
    required int nowMs,
  }) {
    // A. Dynamic Abjad J/R/Z priority (blocked in Mode Kata during entry warm-up, cooldown,
    // or active Kata motion so 1-hand words like SELAMAT/HALO/KAPAN are never hijacked by J/R).
    final entryReadyForAbjad =
        _handEntryMs == null || (nowMs - _handEntryMs!) >= config.warmupMs;
    final shouldRunJz = _mode != DetectionMode.kata ||
        (config.autoSwitchKataToAbjad &&
            !_lockAutoSwitch &&
            entryReadyForAbjad &&
            nowMs >= _autoSwitchBlockedUntilMs &&
            nowMs >= _kataCooldownUntilMs &&
            _kataActiveMotionCount() < 4);
    final pipelineResult = shouldRunJz
        ? _processDynamicJz(
            rawLandmarks: hand.rawLandmarks,
            modelLandmarks: hand.modelLandmarks,
            frameWidth: frameWidth,
            frameHeight: frameHeight,
            nowSec: nowMs / 1000.0,
          )
        : null;

    if (pipelineResult != null && pipelineResult.isDynamic) {
      DetectionMode? switchedTo;
      if (_mode == DetectionMode.kata) {
        _mode = DetectionMode.abjad;
        _seenHandInAbjad = true;
        _resetAbjadSwitchStreak();
        switchedTo = DetectionMode.abjad;
      }
      _resetKataState();
      _resetAbjadState();
      if (pipelineResult.isFreshTrigger) {
        final commit = HybridCommit(
          kind: CommitKind.abjad,
          token: pipelineResult.letter,
        );
        composer.appendCommit(commit);
        _lockedLetterNeedsReset = pipelineResult.letter;
        _neutralResetFrames = 0;

        _lastStatus = LiveStatusData(
          phase: HybridPhase.drawingJz,
          label: pipelineResult.letter,
          confidence: pipelineResult.confidence,
          progress: 1.0,
          isDynamic: true,
          hasHand: true,
          handCount: 1,
          isMoving: true,
        );
        return HybridStepResult(
          liveStatus: _lastStatus,
          commit: commit,
          modeSwitchedTo: switchedTo,
        );
      }

      _lastStatus = LiveStatusData(
        phase: HybridPhase.drawingJz,
        label: pipelineResult.letter,
        confidence: pipelineResult.confidence,
        progress: 1.0,
        isDynamic: true,
        hasHand: true,
        handCount: 1,
        isMoving: false,
      );
      return HybridStepResult(
        liveStatus: _lastStatus,
        modeSwitchedTo: switchedTo,
      );
    }

    if (pipelineResult != null && pipelineResult.isDrawing) {
      DetectionMode? switchedTo;
      if (_mode == DetectionMode.kata) {
        _mode = DetectionMode.abjad;
        _seenHandInAbjad = true;
        _resetAbjadSwitchStreak();
        switchedTo = DetectionMode.abjad;
      }
      // Hold/reset static Abjad and isolate Kata buffer while drawing J/Z
      _resetAbjadState();
      _resetKataState();
      _lastStatus = LiveStatusData(
        phase: HybridPhase.drawingJz,
        label: pipelineResult.letter,
        confidence: pipelineResult.confidence,
        progress: 0.4,
        isDynamic: true,
        hasHand: true,
        handCount: 1,
        isMoving: true,
      );
      return HybridStepResult(
        liveStatus: _lastStatus,
        modeSwitchedTo: switchedTo,
      );
    }

    final singleModelHands = [
      DetectedHand(
        handedness: hand.modelHandedness,
        landmarks: hand.modelLandmarks,
      ),
    ];

    // Explicit Abjad mode: Kata pipeline is 100% disabled.
    if (_mode == DetectionMode.abjad) {
      _resetKataState();
      if (isHandSteady) {
        final precomputedStatic = (_predictStaticMulti == null &&
                pipelineResult != null &&
                !pipelineResult.isDynamic &&
                !pipelineResult.isDrawing)
            ? pipelineResult
            : null;
        return _runStaticAbjadPipeline(
          modelHands: singleModelHands,
          handCount: 1,
          precomputedStatic: precomputedStatic,
          nowMs: nowMs,
        );
      }
      _resetAbjadState();
      _markNeutralMovement();
      _lastStatus = LiveStatusData(
        phase: HybridPhase.stabilizingAbjad,
        hasHand: true,
        handCount: 1,
        isMoving: true,
      );
      return HybridStepResult(liveStatus: _lastStatus);
    }

    // Explicit Kata mode: exact 1:1 mirror of kata/04_test_realtime_kata.py
    // + instant auto-switch to Abjad on valid steady Abjad pose.
    if (_mode == DetectionMode.kata) {
      return _runDirectKataRealtime(
        modelHands: singleModelHands,
        rawStep: rawStep,
        isHandSteady: isHandSteady,
        nowMs: nowMs,
        handCount: 1,
      );
    }

    // B. Auto Hybrid mode: Steady hand -> check 1-shot Kata settlement before Buffer Isolation clears buffer
    if (isHandSteady) {
      if (_steadyFrames <= 2 &&
          nowMs >= _kataCooldownUntilMs &&
          _kataBuffer.length >= config.kataMinFrames &&
          _holdingLetter == null) {
        final settleStep = _tryCommitKataOnSettle(
          modelHands: [
            DetectedHand(
              handedness: hand.modelHandedness,
              landmarks: hand.modelLandmarks,
            ),
          ],
          rawStep: rawStep,
          nowMs: nowMs,
          handCount: 1,
        );
        if (settleStep != null) return settleStep;
      }
      if (_steadyFrames >= config.steadyClearKataFrames) {
        _resetKataState();
      }
      final precomputedStatic = (_predictStaticMulti == null &&
              pipelineResult != null &&
              !pipelineResult.isDynamic &&
              !pipelineResult.isDrawing)
          ? pipelineResult
          : null;
      return _runStaticAbjadPipeline(
        modelHands: [
          DetectedHand(
            handedness: hand.modelHandedness,
            landmarks: hand.modelLandmarks,
          ),
        ],
        handCount: 1,
        precomputedStatic: precomputedStatic,
        nowMs: nowMs,
      );
    }

    // C. Moving 1-hand -> Motion Gate blocks static Abjad; route to Kata
    _resetAbjadState();
    _markNeutralMovement();

    return _runKataPipeline(
      modelHands: [
        DetectedHand(
          handedness: hand.modelHandedness,
          landmarks: hand.modelLandmarks,
        ),
      ],
      rawStep: rawStep,
      isMoving: true,
      nowMs: nowMs,
      handCount: 1,
    );
  }

  /// Direct Kata realtime pipeline aligned with `kata/04_test_realtime_kata.py`,
  /// enhanced with clean sentence segmentation (idle pre-roll guard, anti-stationary
  /// window gate, same-word repeat guard) and fast deadlock-free Kata -> Abjad switch.
  HybridStepResult _runDirectKataRealtime({
    required List<DetectedHand> modelHands,
    required double rawStep,
    required bool isHandSteady,
    required int nowMs,
    required int handCount,
  }) {
    // 1. Check deliberate auto-switch to Abjad whenever hands stop in a valid BISINDO pose
    //    (protected for postKataAbjadGuardMs=400ms right after a Kata commit, rather than
    //    blocking the entire 1000ms Kata cooldown or deadlocking on old transition frames).
    if (rawStep <= config.abjadStableStepMax) {
      final switched = _tryAutoSwitchToAbjad(
        modelHands: modelHands,
        handCount: handCount,
        isHandSteady: isHandSteady,
        nowMs: nowMs,
      );
      if (switched != null) return switched;
    } else {
      _resetAbjadSwitchStreak();
    }

    // 2. Respect post-commit Kata cooldown so transition/settling frames don't leak into next word.
    if (nowMs < _kataCooldownUntilMs) {
      _lastStatus = LiveStatusData(
        phase: HybridPhase.cooldownKata,
        progress: 1.0,
        hasHand: true,
        handCount: handCount,
        isMoving: !isHandSteady,
      );
      return HybridStepResult(liveStatus: _lastStatus);
    }

    // 2b. Optional entry settle guard: ignore initial frames as hand enters frame.
    if (config.kataEntryWarmupFrames > 0 || config.kataEntryWarmupMs > 0) {
      _kataEntryFrames++;
      final elapsedEntry = nowMs - (_handEntryMs ?? nowMs);
      if (_kataEntryFrames <= config.kataEntryWarmupFrames ||
          elapsedEntry < config.kataEntryWarmupMs) {
        _lastStatus = LiveStatusData(
          phase: HybridPhase.warmup,
          hint: 'Siapkan gerakan...',
          progress: 0,
          hasHand: true,
          handCount: handCount,
          isMoving: !isHandSteady,
        );
        return HybridStepResult(liveStatus: _lastStatus);
      }
    }

    // 2c. Sudden-jerk / ballistic velocity spike guard.
    if (rawStep > config.kataMaxSingleStep) {
      _kataSpikeCount++;
    } else if (_kataSpikeCount > 0) {
      _kataSpikeCount--;
    }
    if (_kataSpikeCount >= config.kataMaxSpikeFrames) {
      _kataBuffer.clear();
      _kataMotionBuffer.clear();
      _kataHandCountBuffer.clear();
      _kataVotes.clear();
      _kataWindowStartMs = null;
      _kataSpikeCount = 0;
      _lastStatus = LiveStatusData(
        phase: HybridPhase.bufferingKata,
        hint: 'Gerakan terlalu cepat • ulangi perlahan',
        progress: 0,
        bufferCount: 0,
        bufferTarget: config.kataMinFrames,
        hasHand: true,
        handCount: handCount,
        isMoving: true,
      );
      return HybridStepResult(liveStatus: _lastStatus);
    }

    final effIdleStep = _isLowLight
        ? config.kataIdlePreRollStepMax * 1.45
        : config.kataIdlePreRollStepMax;
    final effMinWindowMotion = _isLowLight
        ? config.kataDirectMinWindowRawMotion * 1.25
        : config.kataDirectMinWindowRawMotion;

    final rawFrameWithMeta = _normalizeTwoHandsWithMeta(modelHands);
    if (rawFrameWithMeta == null) {
      _lastStatus = LiveStatusData(
        phase: HybridPhase.bufferingKata,
        bufferCount: _kataBuffer.length,
        bufferTarget: config.kataMinFrames,
        hasHand: true,
        handCount: handCount,
        isMoving: !isHandSteady,
      );
      return HybridStepResult(liveStatus: _lastStatus);
    }
    final frameWithMeta =
        (_currentPoseMeta5 != null && _currentPoseMeta5!.length >= 5)
            ? KataFrameWithMeta(
                norm126: rawFrameWithMeta.norm126,
                meta6: rawFrameWithMeta.meta6,
                poseMeta5: _currentPoseMeta5!,
              )
            : rawFrameWithMeta;

    // 3. Idle pre-roll guard: while waiting to start the next word with stationary hands,
    //    keep at most 1 pre-roll frame so the upcoming gesture fills cleanly from frame 1,
    //    without wiping a gesture that already started moving (e.g. brief turnaround in HALO).
    final isIdlePreRoll = _kataBuffer.length <= 3 &&
        rawStep <= effIdleStep &&
        (_kataActiveMotionCount() == 0 ||
            (_kataActiveMotionCount() == 1 && _steadyFrames >= 2));
    if (isIdlePreRoll) {
      _kataWindowStartMs = null;
      if (_kataBuffer.isEmpty) {
        _kataBuffer.add(frameWithMeta);
        _kataMotionBuffer.add(rawStep);
        _kataHandCountBuffer.add(handCount);
      } else {
        _kataBuffer[0] = frameWithMeta;
        _kataMotionBuffer[0] = rawStep;
        _kataHandCountBuffer[0] = handCount;
        while (_kataBuffer.length > 1) {
          _kataBuffer.removeLast();
          _kataMotionBuffer.removeLast();
          _kataHandCountBuffer.removeLast();
        }
      }
      _kataVotes.clear();
      _lastStatus = LiveStatusData(
        phase: HybridPhase.bufferingKata,
        bufferCount: _kataBuffer.length,
        bufferTarget: config.kataMinFrames,
        progress: 0,
        hasHand: true,
        handCount: handCount,
        isMoving: false,
      );
      return HybridStepResult(liveStatus: _lastStatus);
    }

    if (_kataBuffer.length >= config.kataSequenceLen) {
      _kataBuffer.removeAt(0);
      _kataMotionBuffer.removeAt(0);
      _kataHandCountBuffer.removeAt(0);
    }
    _kataBuffer.add(frameWithMeta);
    _kataMotionBuffer.add(rawStep);
    _kataHandCountBuffer.add(handCount);
    if (_kataBuffer.length <= 2 || _kataWindowStartMs == null) {
      _kataWindowStartMs ??= nowMs;
    }

    final bufLen = _kataBuffer.length;
    if (bufLen < config.kataMinFrames) {
      _lastStatus = LiveStatusData(
        phase: HybridPhase.bufferingKata,
        bufferCount: bufLen,
        bufferTarget: config.kataMinFrames,
        progress: bufLen / config.kataMinFrames,
        hasHand: true,
        handCount: handCount,
        isMoving: true,
      );
      return HybridStepResult(liveStatus: _lastStatus);
    }

    // 4. Anti-stationary window guard: require sustained multi-frame motion
    //    (>= kataDirectMinMovingFrames and total energy >= effMinWindowMotion)
    //    so resting hands or tiny non-sign fidgets never fire phantom/duplicate words.
    var sumRawMotion = 0.0;
    var movingFrames = 0;
    for (final m in _kataMotionBuffer) {
      sumRawMotion += m;
      if (m > effIdleStep) movingFrames++;
    }
    if (sumRawMotion < effMinWindowMotion ||
        movingFrames < config.kataDirectMinMovingFrames) {
      final normStep = computeKataWindowNormStep(
        _kataBuffer.map((f) => f.norm126).toList(growable: false),
      );
      if (normStep < config.kataMinNormStep ||
          movingFrames < config.kataDirectMinMovingFrames) {
        _kataVotes.clear();
        _kataWindowStartMs = null;
        while (_kataBuffer.length > 1) {
          _kataBuffer.removeAt(0);
          _kataMotionBuffer.removeAt(0);
          _kataHandCountBuffer.removeAt(0);
        }
        _lastStatus = LiveStatusData(
          phase: HybridPhase.bufferingKata,
          bufferCount: _kataBuffer.length,
          bufferTarget: config.kataMinFrames,
          progress: 0,
          hasHand: true,
          handCount: handCount,
          isMoving: false,
        );
        return HybridStepResult(liveStatus: _lastStatus);
      }
    }

    // 4b. Minimum gesture duration guard to block quick flicks/scratches.
    if (config.kataMinDurationMs > 0 &&
        _kataWindowStartMs != null &&
        (nowMs - _kataWindowStartMs!) < config.kataMinDurationMs) {
      _lastStatus = LiveStatusData(
        phase: HybridPhase.bufferingKata,
        bufferCount: bufLen,
        bufferTarget: config.kataSequenceLen,
        progress: ((nowMs - _kataWindowStartMs!) / config.kataMinDurationMs)
            .clamp(0.0, 0.85),
        hasHand: true,
        handCount: handCount,
        isMoving: true,
      );
      return HybridStepResult(liveStatus: _lastStatus);
    }

    final resampled = resampleKataSequence(
      _kataBuffer,
      targetLen: config.kataSequenceLen,
    );
    final sequence30 = _buildKataSequence(resampled);
    final pred = _predictKata(sequence30);
    final isNegative = _isNegativeKataPrediction(pred);
    final passesEntropy = pred != null && _passesKataEntropy(pred);
    final passesOod = _passesKataOod(pred);
    final isStrictPair = pred != null && _isStrictKataPair(pred);
    final reqConf = isStrictPair
        ? math.max(config.kataDirectConf, 0.85)
        : config.kataDirectConf;
    final reqMargin = isStrictPair
        ? math.max(config.kataDirectMinMargin, 0.35)
        : config.kataDirectMinMargin;
    final margin = pred != null ? computePredictionMargin(pred) : 0.0;
    final blockedByRepeat = pred != null &&
        _lastCommittedKata == pred.letter &&
        (nowMs - _lastCommittedKataMs) < config.kataRepeatGuardMs;
    final confident = pred != null &&
        !isNegative &&
        passesEntropy &&
        passesOod &&
        !blockedByRepeat &&
        pred.confidence >= reqConf &&
        margin >= reqMargin;

    if (confident) {
      if (_kataVotes.length >= config.kataJendelaSuara) {
        _kataVotes.removeFirst();
      }
      _kataVotes.addLast(pred.letter);
      final allSame = _kataVotes.length >= config.kataMinSuara &&
          _kataVotes.every((v) => v == pred.letter);
      if (allSame) {
        final commit = HybridCommit(kind: CommitKind.kata, token: pred.letter);
        composer.appendCommit(commit);
        _resetKataState();
        _resetAbjadState(clearTwinGuard: true);
        _resetAbjadSwitchStreak();
        _kataCooldownUntilMs = nowMs + config.kataCooldownMs;
        _lastCommittedKata = pred.letter;
        _lastCommittedKataMs = nowMs;

        _lastStatus = LiveStatusData(
          phase: HybridPhase.bufferingKata,
          label: SmartTextComposer.formatWordLabel(pred.letter),
          confidence: pred.confidence,
          progress: 1.0,
          bufferCount: 0,
          bufferTarget: config.kataMinFrames,
          hasHand: true,
          handCount: handCount,
          isMoving: true,
        );
        return HybridStepResult(liveStatus: _lastStatus, commit: commit);
      }
    } else {
      _kataVotes.clear();
    }

    final showLabel = pred != null &&
            !isNegative &&
            passesEntropy &&
            passesOod &&
            !blockedByRepeat &&
            pred.confidence >= config.kataAmbangTampil
        ? SmartTextComposer.formatWordLabel(pred.letter)
        : null;
    _lastStatus = LiveStatusData(
      phase: HybridPhase.bufferingKata,
      label: showLabel,
      confidence: passesOod ? (pred?.confidence ?? 0) : 0,
      progress: _kataVotes.isNotEmpty
          ? _kataVotes.length / config.kataMinSuara
          : 0.5,
      bufferCount: bufLen,
      bufferTarget: config.kataSequenceLen,
      hasHand: true,
      handCount: handCount,
      isMoving: true,
    );
    return HybridStepResult(liveStatus: _lastStatus);
  }

  /// Evaluates a strict 1-shot commit when a crisp 12+ frame Kata gesture finishes
  /// and the user immediately lowers their hand out of frame (e.g. a quick HALO wave).
  HybridStepResult? _tryCommitKataOnHandExit({required int nowMs}) {
    if (config.kataExitRequirePriorVote && _kataVotes.isEmpty) {
      return null;
    }
    if (config.kataMinDurationMs > 0 &&
        _kataWindowStartMs != null &&
        (nowMs - _kataWindowStartMs!) < config.kataMinDurationMs) {
      return null;
    }
    final effIdleStep = _isLowLight
        ? config.kataIdlePreRollStepMax * 1.45
        : config.kataIdlePreRollStepMax;
    final effMinWindowMotion = _isLowLight
        ? config.kataDirectMinWindowRawMotion * 1.25
        : config.kataDirectMinWindowRawMotion;
    var sumRawMotion = 0.0;
    var movingFrames = 0;
    for (final m in _kataMotionBuffer) {
      sumRawMotion += m;
      if (m > effIdleStep) movingFrames++;
    }
    if (sumRawMotion < effMinWindowMotion ||
        movingFrames < config.kataDirectMinMovingFrames) {
      return null;
    }

    final resampled = resampleKataSequence(
      _kataBuffer,
      targetLen: config.kataSequenceLen,
    );
    final seq = _buildKataSequence(resampled);
    final pred = _predictKata(seq);
    if (pred == null ||
        _isNegativeKataPrediction(pred) ||
        !_passesKataEntropy(pred) ||
        !_passesKataOod(pred)) {
      return null;
    }

    final blockedByRepeat = _lastCommittedKata == pred.letter &&
        (nowMs - _lastCommittedKataMs) < config.kataRepeatGuardMs;
    if (blockedByRepeat) return null;

    final isStrictPair = _isStrictKataPair(pred);
    final reqConf = isStrictPair
        ? math.max(config.kataDirectExitConf, 0.88)
        : config.kataDirectExitConf;
    final reqMargin = isStrictPair
        ? math.max(config.kataDirectExitMinMargin, 0.35)
        : config.kataDirectExitMinMargin;
    final margin = computePredictionMargin(pred);
    if (pred.confidence < reqConf || margin < reqMargin) {
      return null;
    }

    final commit = HybridCommit(kind: CommitKind.kata, token: pred.letter);
    composer.appendCommit(commit);
    _resetKataState();
    _resetAbjadState(clearTwinGuard: true);
    _resetAbjadSwitchStreak();
    _kataCooldownUntilMs = nowMs + config.kataCooldownMs;
    _lastCommittedKata = pred.letter;
    _lastCommittedKataMs = nowMs;

    _lastStatus = LiveStatusData(
      phase: HybridPhase.bufferingKata,
      label: SmartTextComposer.formatWordLabel(pred.letter),
      confidence: pred.confidence,
      progress: 1.0,
      bufferCount: 0,
      bufferTarget: config.kataMinFrames,
      hasHand: false,
      handCount: 0,
      isMoving: false,
    );
    return HybridStepResult(liveStatus: _lastStatus, commit: commit);
  }

  HybridStepResult? _tryAutoSwitchToAbjad({
    required List<DetectedHand> modelHands,
    required int handCount,
    required bool isHandSteady,
    required int nowMs,
  }) {
    final entryReady =
        _handEntryMs == null || (nowMs - _handEntryMs!) >= config.warmupMs;
    final inPostKataGuard = _lastCommittedKata != null &&
        (nowMs - _lastCommittedKataMs) < config.postKataAbjadGuardMs;
    if (!config.autoSwitchKataToAbjad ||
        _lockAutoSwitch ||
        !entryReady ||
        nowMs < _autoSwitchBlockedUntilMs ||
        inPostKataGuard ||
        _kataVotes.isNotEmpty) {
      _resetAbjadSwitchStreak();
      return null;
    }

    PredictionResult? pred;
    if (_predictStaticMulti != null) {
      final frameWithMeta = _normalizeTwoHandsWithMeta(modelHands);
      if (frameWithMeta != null) {
        pred = _predictStaticMulti(
          frameWithMeta.norm126,
          handCount: handCount,
        );
      }
    } else if (_predictStatic != null && modelHands.isNotEmpty) {
      final features = _normalizeSingle(modelHands.first.landmarks);
      if (features != null) {
        pred = _predictStatic(features);
      }
    }

    final isValidAbjad = pred != null &&
        pred.letter != '?' &&
        pred.rejectReason == null &&
        pred.confidence >= config.autoSwitchAbjadConf;
    if (!isValidAbjad) {
      _resetAbjadSwitchStreak();
      return null;
    }

    // Letters whose static shape closely overlaps Kata hand poses (e.g. flat palm 'Z' vs MALAM)
    // require full smoothed stillness (isHandSteady) and a longer intentional hold
    // so Kata gestures never get hijacked into Abjad.
    final isSlowLetter = config.autoSwitchSlowLetters.contains(pred.letter);
    if (isSlowLetter && !isHandSteady) {
      _resetAbjadSwitchStreak();
      return null;
    }

    if (_abjadSwitchLetter != pred.letter) {
      _abjadSwitchLetter = pred.letter;
      _abjadSwitchStreak = 1;
      _abjadSwitchStartMs = nowMs;
    } else {
      _abjadSwitchStreak++;
    }

    final requiredFrames = isSlowLetter
        ? config.autoSwitchSlowLetterFrames
        : config.autoSwitchAbjadFrames;
    if (_abjadSwitchStreak < requiredFrames) {
      return null;
    }

    final switchStartMs = _abjadSwitchStartMs ?? nowMs;
    _mode = DetectionMode.abjad;
    _seenHandInAbjad = true;
    _smoothedStepMotion = 0;
    _resetAbjadSwitchStreak();
    _resetKataState();
    _resetAbjadState();
    // Carry forward hold start timestamp so total hold duration stays responsive (~550 ms)
    _candidateLetter = pred.letter;
    _candidateFirstSeenMs = switchStartMs;
    for (var i = 0; i < config.abjadMinSuara - 1; i++) {
      _abjadVotes.addLast(pred.letter);
    }

    final abjadStep = _runStaticAbjadPipeline(
      modelHands: modelHands,
      handCount: handCount,
      precomputedStatic: pred,
      nowMs: nowMs,
    );
    return HybridStepResult(
      liveStatus: abjadStep.liveStatus,
      commit: abjadStep.commit,
      autoSpaceAdded: abjadStep.autoSpaceAdded,
      modeSwitchedTo: DetectionMode.abjad,
    );
  }

  void _markNeutralMovement() {
    if (_lockedLetterNeedsReset != null) {
      _neutralResetFrames++;
      if (_neutralResetFrames >= config.abjadMinFrameNetralReset) {
        _lockedLetterNeedsReset = null;
        _neutralResetFrames = 0;
      }
    }
  }

  HybridStepResult _runStaticAbjadPipeline({
    required List<DetectedHand> modelHands,
    required int handCount,
    PredictionResult? precomputedStatic,
    required int nowMs,
  }) {
    if (_lastAbjadHandCount != null && _lastAbjadHandCount != handCount) {
      _resetAbjadState();
    }
    _lastAbjadHandCount = handCount;

    PredictionResult? pred = precomputedStatic;
    if (pred == null && _predictStaticMulti != null) {
      final frameWithMeta = _normalizeTwoHandsWithMeta(modelHands);
      if (frameWithMeta == null) {
        _resetAbjadState();
        _lastStatus = LiveStatusData(
          phase: HybridPhase.stabilizingAbjad,
          hasHand: true,
          handCount: handCount,
        );
        return HybridStepResult(liveStatus: _lastStatus);
      }
      pred = _predictStaticMulti(
        frameWithMeta.norm126,
        handCount: handCount,
      );
    } else if (pred == null &&
        _predictStatic != null &&
        modelHands.isNotEmpty) {
      final features = _normalizeSingle(modelHands.first.landmarks);
      if (features == null) {
        _resetAbjadState();
        _lastStatus = LiveStatusData(
          phase: HybridPhase.stabilizingAbjad,
          hasHand: true,
          handCount: handCount,
        );
        return HybridStepResult(liveStatus: _lastStatus);
      }
      pred = _predictStatic(features);
    }
    final confident = pred != null &&
        pred.letter != '?' &&
        pred.confidence >= config.abjadAmbangYakin;
    final letter = confident ? pred.letter : null;

    if (_abjadVotes.length >= config.abjadJendela) {
      _abjadVotes.removeFirst();
    }
    _abjadVotes.addLast(letter);

    if (letter != null) {
      if (_candidateLetter != letter) {
        _candidateLetter = letter;
        _candidateFirstSeenMs = nowMs;
      }
    } else if (_candidateLetter != null &&
        !_abjadVotes.any((v) => v == _candidateLetter)) {
      _candidateLetter = null;
      _candidateFirstSeenMs = null;
    }

    // Check majority vote in window
    String? majorityLetter;
    var majorityCount = 0;
    if (_abjadVotes.isNotEmpty) {
      final counts = <String, int>{};
      for (final vote in _abjadVotes) {
        if (vote == null) continue;
        final c = (counts[vote] ?? 0) + 1;
        counts[vote] = c;
        if (c > majorityCount) {
          majorityCount = c;
          majorityLetter = vote;
        }
      }
    }

    // Track neutral reset so twin letters ("AA") can be typed cleanly
    if (_lockedLetterNeedsReset != null) {
      if (letter != _lockedLetterNeedsReset) {
        _neutralResetFrames++;
        if (_neutralResetFrames >= config.abjadMinFrameNetralReset) {
          _lockedLetterNeedsReset = null;
          _neutralResetFrames = 0;
        }
      } else {
        _neutralResetFrames = 0;
      }
    }

    if (majorityLetter == null || majorityCount < config.abjadMinSuara) {
      _holdingLetter = null;
      _holdStartMs = null;
      final previewConf = pred?.confidence ?? 0.0;
      final showPreview = pred != null &&
          pred.letter != '?' &&
          previewConf >= config.abjadAmbangTampil;
      _lastStatus = LiveStatusData(
        phase: HybridPhase.stabilizingAbjad,
        label: showPreview ? pred.letter : null,
        hint: showPreview ? null : pred?.rejectReason,
        confidence: previewConf,
        progress: 0,
        hasHand: true,
        handCount: handCount,
      );
      return HybridStepResult(liveStatus: _lastStatus);
    }

    // Buffer isolation: steady Abjad consensus wipes any Kata transition frames.
    _resetKataState();

    // Waiting for neutral reset before re-locking same twin letter
    if (_lockedLetterNeedsReset == majorityLetter) {
      _holdingLetter = null;
      _holdStartMs = null;
      _lastStatus = LiveStatusData(
        phase: HybridPhase.stabilizingAbjad,
        label: majorityLetter,
        confidence: pred?.confidence ?? 0,
        progress: 1.0,
        hasHand: true,
        handCount: handCount,
      );
      return HybridStepResult(liveStatus: _lastStatus);
    }

    if (_holdingLetter != majorityLetter) {
      _holdingLetter = majorityLetter;
      _holdStartMs =
          (_candidateLetter == majorityLetter ? _candidateFirstSeenMs : null) ??
              nowMs;
    }

    final poseGerakDynamic =
        handCount == 1 && (_isDynamicPoseActive?.call() ?? false);
    final holdTargetMs =
        (poseGerakDynamic || config.poseGerakAwal.contains(majorityLetter))
            ? config.abjadTahanPoseGerakMs
            : config.abjadTahanMs;
    final elapsed = nowMs - (_holdStartMs ?? nowMs);
    final progress = (elapsed / holdTargetMs).clamp(0.0, 1.0);

    if (elapsed >= holdTargetMs) {
      final commit = HybridCommit(
        kind: CommitKind.abjad,
        token: majorityLetter,
      );
      composer.appendCommit(commit);
      _lockedLetterNeedsReset = majorityLetter;
      _neutralResetFrames = 0;
      _candidateLetter = null;
      _candidateFirstSeenMs = null;
      _holdingLetter = null;
      _holdStartMs = null;
      _resetKataState();

      _lastStatus = LiveStatusData(
        phase: HybridPhase.stabilizingAbjad,
        label: majorityLetter,
        confidence: pred?.confidence ?? config.abjadAmbangYakin,
        progress: 1.0,
        hasHand: true,
        handCount: handCount,
      );
      return HybridStepResult(liveStatus: _lastStatus, commit: commit);
    }

    _lastStatus = LiveStatusData(
      phase: HybridPhase.stabilizingAbjad,
      label: majorityLetter,
      confidence: pred?.confidence ?? config.abjadAmbangYakin,
      progress: progress,
      hasHand: true,
      handCount: handCount,
    );
    return HybridStepResult(liveStatus: _lastStatus);
  }

  bool _windowIsTwoHands(int currentHandCount) {
    if (currentHandCount >= 2) return true;
    if (_kataHandCountBuffer.isEmpty) return false;
    var twoHandFrames = 0;
    for (final c in _kataHandCountBuffer) {
      if (c >= 2) twoHandFrames++;
    }
    return twoHandFrames * 3 >= _kataHandCountBuffer.length;
  }

  bool _kataWindowPassesMotion({required bool isTwoHandWindow}) {
    final bufLen = _kataMotionBuffer.length;
    if (bufLen < config.kataMinFrames) return false;

    var sumRawMotion = 0.0;
    var activeMotionFrames = 0;
    for (final m in _kataMotionBuffer) {
      sumRawMotion += m;
      if (m > config.abjadStableStepMax) activeMotionFrames++;
    }
    final meanRaw = sumRawMotion / bufLen;

    if (!isTwoHandWindow) {
      return sumRawMotion >= config.kata1HandMinWindowRawMotion &&
          activeMotionFrames >= config.kata1HandMinActiveFrames &&
          meanRaw >= 0.0085;
    }

    final normStep = computeKataWindowNormStep(
      _kataBuffer.map((f) => f.norm126).toList(growable: false),
    );
    final hasRawEnergy =
        sumRawMotion >= config.kata2HandMinWindowRawMotion && meanRaw >= 0.006;
    final hasRelaxedEnergy =
        sumRawMotion >= config.kata2HandMinWindowRawMotionRelaxed &&
            normStep >= config.kataMinNormStep;
    return hasRawEnergy || hasRelaxedEnergy;
  }

  HybridStepResult? _tryCommitKataOnSettle({
    required List<DetectedHand> modelHands,
    required double rawStep,
    required int nowMs,
    required int handCount,
  }) {
    final isTwoHandWindow = _windowIsTwoHands(handCount);
    if (!_kataWindowPassesMotion(isTwoHandWindow: isTwoHandWindow)) {
      return null;
    }

    final resampled = resampleKataSequence(
      _kataBuffer,
      targetLen: config.kataSequenceLen,
    );
    final seq132 = _buildKataSequence(resampled);
    final pred = _predictKata(seq132);
    if (pred == null ||
        _isNegativeKataPrediction(pred) ||
        !_passesKataEntropy(pred) ||
        !_passesKataOod(pred)) {
      return null;
    }

    final baseConf = isTwoHandWindow
        ? config.kata2HandAmbangYakin
        : config.kata1HandAmbangYakin;
    final baseMargin =
        isTwoHandWindow ? config.kata2HandMinMargin : config.kata1HandMinMargin;
    final isStrictPair = _isStrictKataPair(pred);
    final ambangYakin = isStrictPair ? math.max(baseConf, 0.85) : baseConf;
    final minMargin = isStrictPair ? math.max(baseMargin, 0.35) : baseMargin;
    final margin = computePredictionMargin(pred);
    final confident = pred.confidence >= ambangYakin && margin >= minMargin;
    if (!confident) return null;

    var priorVotes = 0;
    for (final v in _kataVotes) {
      if (v == pred.letter) priorVotes++;
    }
    final strongSettle = pred.confidence >= config.kataSettleConfThreshold &&
        margin >= config.kataSettleMarginThreshold &&
        priorVotes >= 1;
    final voteComplete = (priorVotes + 1) >= config.kataMinSuara;
    if (!strongSettle && !voteComplete) return null;

    final commit = HybridCommit(kind: CommitKind.kata, token: pred.letter);
    composer.appendCommit(commit);
    _resetKataState();
    _resetAbjadState(clearTwinGuard: true);
    _kataCooldownUntilMs = nowMs + config.kataCooldownMs;

    _lastStatus = LiveStatusData(
      phase: HybridPhase.bufferingKata,
      label: SmartTextComposer.formatWordLabel(pred.letter),
      confidence: pred.confidence,
      progress: 1.0,
      bufferCount: 0,
      bufferTarget: config.kataMinFrames,
      hasHand: true,
      handCount: handCount,
      isMoving: false,
    );
    return HybridStepResult(liveStatus: _lastStatus, commit: commit);
  }

  HybridStepResult _runKataPipeline({
    required List<DetectedHand> modelHands,
    required double rawStep,
    required bool isMoving,
    required int nowMs,
    required int handCount,
  }) {
    if (nowMs < _kataCooldownUntilMs) {
      _lastStatus = LiveStatusData(
        phase: HybridPhase.cooldownKata,
        progress: 1.0,
        hasHand: true,
        handCount: handCount,
        isMoving: isMoving,
      );
      return HybridStepResult(liveStatus: _lastStatus);
    }

    final rawFrameWithMeta = _normalizeTwoHandsWithMeta(modelHands);
    if (rawFrameWithMeta == null) {
      _lastStatus = LiveStatusData(
        phase: HybridPhase.bufferingKata,
        bufferCount: _kataBuffer.length,
        bufferTarget: config.kataMinFrames,
        hasHand: true,
        handCount: handCount,
        isMoving: isMoving,
      );
      return HybridStepResult(liveStatus: _lastStatus);
    }
    final frameWithMeta =
        (_currentPoseMeta5 != null && _currentPoseMeta5!.length >= 5)
            ? KataFrameWithMeta(
                norm126: rawFrameWithMeta.norm126,
                meta6: rawFrameWithMeta.meta6,
                poseMeta5: _currentPoseMeta5!,
              )
            : rawFrameWithMeta;

    if (_kataBuffer.length >= config.kataSequenceLen) {
      _kataBuffer.removeAt(0);
      _kataMotionBuffer.removeAt(0);
      _kataHandCountBuffer.removeAt(0);
    }
    _kataBuffer.add(frameWithMeta);
    _kataMotionBuffer.add(rawStep);
    _kataHandCountBuffer.add(handCount);

    // While hands sit idly before a gesture starts, keep only a 1-frame pre-roll
    // so an ensuing 1-shot movement starts cleanly without dead stationary lead-in frames.
    if (!isMoving && _kataBuffer.length > 1) {
      var activeCount = 0;
      for (final m in _kataMotionBuffer) {
        if (m > config.abjadStableStepMax) activeCount++;
      }
      if (activeCount < 2) {
        while (_kataBuffer.length > 1) {
          _kataBuffer.removeAt(0);
          _kataMotionBuffer.removeAt(0);
          _kataHandCountBuffer.removeAt(0);
        }
      }
    }

    final bufLen = _kataBuffer.length;
    if (bufLen < config.kataMinFrames) {
      _lastStatus = LiveStatusData(
        phase: HybridPhase.bufferingKata,
        bufferCount: bufLen,
        bufferTarget: config.kataMinFrames,
        progress: isMoving ? bufLen / config.kataMinFrames : 0,
        hasHand: true,
        handCount: handCount,
        isMoving: isMoving,
      );
      return HybridStepResult(liveStatus: _lastStatus);
    }

    final isTwoHandWindow = _windowIsTwoHands(handCount);
    if (!_kataWindowPassesMotion(isTwoHandWindow: isTwoHandWindow)) {
      _kataVotes.clear();
      // Trim stale stationary pre-roll so a subsequent 1-shot movement captures cleanly from its start.
      while (_kataBuffer.length > 1) {
        _kataBuffer.removeAt(0);
        _kataMotionBuffer.removeAt(0);
        _kataHandCountBuffer.removeAt(0);
      }
      _lastStatus = LiveStatusData(
        phase: HybridPhase.bufferingKata,
        bufferCount: _kataBuffer.length,
        bufferTarget: config.kataMinFrames,
        progress: 0,
        hasHand: true,
        handCount: handCount,
        isMoving: false,
      );
      return HybridStepResult(liveStatus: _lastStatus);
    }

    final baseConf = isTwoHandWindow
        ? config.kata2HandAmbangYakin
        : config.kata1HandAmbangYakin;
    final baseMargin =
        isTwoHandWindow ? config.kata2HandMinMargin : config.kata1HandMinMargin;

    final resampled = resampleKataSequence(
      _kataBuffer,
      targetLen: config.kataSequenceLen,
    );
    final sequence30 = _buildKataSequence(resampled);
    final pred = _predictKata(sequence30);
    final isNegative = _isNegativeKataPrediction(pred);
    final passesEntropy = pred != null && _passesKataEntropy(pred);
    final passesOod = _passesKataOod(pred);
    final isStrictPair = pred != null && _isStrictKataPair(pred);
    final ambangYakin = isStrictPair ? math.max(baseConf, 0.85) : baseConf;
    final minMargin = isStrictPair ? math.max(baseMargin, 0.35) : baseMargin;
    final margin = pred != null ? computePredictionMargin(pred) : 0.0;
    final confident = pred != null &&
        !isNegative &&
        passesEntropy &&
        passesOod &&
        pred.confidence >= ambangYakin &&
        margin >= minMargin;

    if (_kataVotes.length >= config.kataJendelaSuara) {
      _kataVotes.removeFirst();
    }
    _kataVotes.addLast(confident ? pred.letter : null);

    String? bestWord;
    var bestCount = 0;
    final counts = <String, int>{};
    for (final vote in _kataVotes) {
      if (vote == null) continue;
      final c = (counts[vote] ?? 0) + 1;
      counts[vote] = c;
      if (c > bestCount) {
        bestCount = c;
        bestWord = vote;
      }
    }

    if (bestWord != null && bestCount >= config.kataMinSuara) {
      final commit = HybridCommit(kind: CommitKind.kata, token: bestWord);
      composer.appendCommit(commit);
      _resetKataState();
      _resetAbjadState(clearTwinGuard: true);
      _kataCooldownUntilMs = nowMs + config.kataCooldownMs;

      _lastStatus = LiveStatusData(
        phase: HybridPhase.bufferingKata,
        label: SmartTextComposer.formatWordLabel(bestWord),
        confidence: pred?.confidence ?? ambangYakin,
        progress: 1.0,
        bufferCount: 0,
        bufferTarget: config.kataMinFrames,
        hasHand: true,
        handCount: handCount,
        isMoving: isMoving,
      );
      return HybridStepResult(liveStatus: _lastStatus, commit: commit);
    }

    final showLabel = pred != null &&
            !isNegative &&
            passesEntropy &&
            passesOod &&
            pred.confidence >= config.kataAmbangTampil
        ? SmartTextComposer.formatWordLabel(pred.letter)
        : null;
    _lastStatus = LiveStatusData(
      phase: HybridPhase.bufferingKata,
      label: showLabel,
      confidence: passesOod ? (pred?.confidence ?? 0) : 0,
      progress: bestCount > 0 ? bestCount / config.kataMinSuara : 0.65,
      bufferCount: bufLen,
      bufferTarget: config.kataSequenceLen,
      hasHand: true,
      handCount: handCount,
      isMoving: isMoving,
    );
    return HybridStepResult(liveStatus: _lastStatus);
  }

  static bool _isStrictKataPair(PredictionResult pred) {
    const strict = {'APA', 'BAGAIMANA'};
    if (strict.contains(pred.letter)) return true;
    if (pred.top3.length >= 2 && strict.contains(pred.top3[1].key)) return true;
    return false;
  }
}
