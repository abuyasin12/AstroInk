/**
 * The shapes AsterInk knows, with Dutch and English names. `available`: recognised by the current
 * recognizer (all of them since the solids were added, docs/plan-shape-recognition.md).
 */

export type Shape2D =
  | "line" | "dashed_line" | "arrow" | "dashed_arrow"
  | "dot" | "circle" | "ellipse"
  | "triangle" | "square" | "rectangle" | "rhombus" | "parallelogram" | "trapezium" | "quadrilateral"
  | "pentagon" | "hexagon" | "octagon" | "polygon"
  | "heart" | "star" | "cloud" | "speech_bubble";

export type Shape3D =
  | "cube" | "cylinder" | "cone" | "sphere" | "square_pyramid" | "triangular_pyramid"
  | "hemisphere" | "frustum" | "ellipsoid";

export type ShapeKind = Shape2D | Shape3D;

export interface ShapeInfo {
  readonly kind: ShapeKind;
  readonly nl: string;
  readonly en: string;
  readonly dim: 2 | 3;
  readonly available: boolean;
}

const s2 = (kind: Shape2D, nl: string, en: string): ShapeInfo => ({ kind, nl, en, dim: 2, available: true });
const s3 = (kind: Shape3D, nl: string, en: string): ShapeInfo => ({ kind, nl, en, dim: 3, available: true });

export const SHAPES: readonly ShapeInfo[] = [
  s2("line", "lijn", "line"),
  s2("dashed_line", "stippellijn", "dashed line"),
  s2("arrow", "pijl", "arrow"),
  s2("dashed_arrow", "gestippelde pijl", "dashed arrow"),
  s2("dot", "rondje (stip)", "dot"),
  s2("circle", "cirkel", "circle"),
  s2("ellipse", "ovaal", "ellipse"),
  s2("triangle", "driehoek", "triangle"),
  s2("square", "vierkant", "square"),
  s2("rectangle", "rechthoek", "rectangle"),
  s2("rhombus", "ruit", "rhombus"),
  s2("parallelogram", "parallellogram", "parallelogram"),
  s2("trapezium", "trapezium", "trapezoid"),
  s2("quadrilateral", "vierhoek", "quadrilateral"),
  s2("pentagon", "vijfhoek", "pentagon"),
  s2("hexagon", "zeshoek", "hexagon"),
  s2("octagon", "achthoek", "octagon"),
  s2("polygon", "veelhoek", "polygon"),
  s2("heart", "hartje", "heart"),
  s2("star", "ster", "star"),
  s2("cloud", "wolkje", "cloud"),
  s2("speech_bubble", "praatballon", "speech bubble"),
  s3("cube", "kubus", "cube"),
  s3("cylinder", "cilinder", "cylinder"),
  s3("cone", "kegel", "cone"),
  s3("sphere", "bol", "sphere"),
  s3("square_pyramid", "vierzijdige piramide", "square pyramid"),
  s3("triangular_pyramid", "driezijdige piramide (viervlak)", "triangular pyramid (tetrahedron)"),
  s3("hemisphere", "halve bol", "hemisphere"),
  s3("frustum", "pudding (afgeknotte kegel)", "frustum (pudding)"),
  s3("ellipsoid", "ovale bol", "ellipsoid"),
];

const BY_KIND = new Map(SHAPES.map((s) => [s.kind, s]));
export const shapeInfo = (k: ShapeKind): ShapeInfo => BY_KIND.get(k)!;
