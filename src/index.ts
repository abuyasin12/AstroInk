export { DEFAULT_LIMITS, InkValidationError, validateInk } from "./contract/ink.ts";
export type { InkErrorCode, InkLimits, InkPoint, Stroke } from "./contract/ink.ts";
export type {
  Alternative,
  SymbolCandidate,
  Diagnostics,
  RecognitionError,
  RecognitionResult,
  RecognitionStatus,
} from "./contract/result.ts";
export { PROFILES } from "./notation/profiles.ts";
export type { NotationProfile, ProfileId } from "./notation/profiles.ts";
export { isIncomplete, n, walk } from "./notation/tree.ts";
export { fromLatex, fromLatexTokens, tokenizeLatex } from "./notation/fromLatex.ts";
export type { LatexToken } from "./notation/fromLatex.ts";
export type * from "./notation/tree.ts";
export { toLatex } from "./output/latex.ts";
export type { LatexOptions } from "./output/latex.ts";
export { toMathML } from "./output/mathml.ts";
export { toMathJson, toMathJsonResult } from "./output/mathjson.ts";
export type { MathJson, MathJsonResult } from "./output/mathjson.ts";
export { compile, freeVariables, plotOf } from "./compute/plot.ts";
export type { Plot } from "./compute/plot.ts";
export { graphOf, graphSvg, numberNl, pan, standardView, startValues, zoom } from "./compute/graph.ts";
export type { Graph, Pt as GraphPoint, SvgOptions, View } from "./compute/graph.ts";
export type { MathMLOptions } from "./output/mathml.ts";
export { createRecognizer } from "./recognizer.ts";
export type {
  Correction,
  ModelInput,
  ModelOutput,
  RecognitionModel,
  RecognitionRequest,
  Recognizer,
  RecognizerOptions,
} from "./recognizer.ts";
export { CharLm } from "./text/charLm.ts";
export type { CharLmData } from "./text/charLm.ts";
export { ctcBeamLm, ctcBeamLmNBest, ctcGreedy, visualOrder } from "./text/ctcLm.ts";
export { charDistribution, ctcSpans, textCandidates, UNCALIBRATED } from "./text/candidates.ts";
export type { Calibration, Candidate, CandidateInput, CharResult, TextCandidates, WordResult } from "./text/candidates.ts";
export type { CtcBeamOptions } from "./text/ctcLm.ts";
export { renderLineImage } from "./text/lineImage.ts";
export type { LineImage, LineImageOptions } from "./text/lineImage.ts";
export { createTextRecognizer } from "./text/textRecognizer.ts";
export type { TextModelOptions, TextRecognizer, TextResult } from "./text/textRecognizer.ts";
export { loadPackage, SCRIPTS, SHAPE_ALIGNMENT, SHAPES_PACKAGE, STROKE_ALIGNMENT } from "./packages.ts";
export { recognizeShapes } from "./shapes/recognize.ts";
export type { Geometry, ShapeCandidate, ShapeOptions, ShapeResult } from "./shapes/recognize.ts";
export { SHAPES, shapeInfo } from "./shapes/catalog.ts";
export type { Shape2D, Shape3D, ShapeInfo, ShapeKind } from "./shapes/catalog.ts";
export type { Pt } from "./shapes/geometry.ts";
export { angles, DIMS, drawPoint, extent, NAMES_NL, pickPoint, renderSolid, rotation, sectionOf, solidSvg } from "./shapes/solid3d.ts";
export type { Model3D, Section, SectionDrawing, SolidKind } from "./shapes/solid3d.ts";
export type { SolidGeometry } from "./shapes/solids.ts";
export type { InkRecognizer, InkResult, PackageLoader, PackageManifest, Script, StrokeAlignmentInfo } from "./packages.ts";
export { InkStore, indexedDbBackend, memoryBackend } from "./store/inkStore.ts";
export type { LocalRecognition, LocalRevision, StoreBackend, SyncOptions } from "./store/inkStore.ts";
