/**
 * Notation profiles control how numbers and lists are *written*.
 * The tree always stores numbers canonically with "." so that a profile switch
 * never changes the meaning of a recognized formula.
 */
export interface NotationProfile {
  readonly id: string;
  readonly decimalSeparator: "." | ",";
  readonly listSeparator: "," | ";";
  /**
   * Where the base of a logarithm is written. The tree always stores log with a
   * subscript base; "prescript" writes the Dutch school form ²log(8).
   */
  readonly logBase: "subscript" | "prescript";
}

export const PROFILES = Object.freeze({
  /** International: 1.5, (1, 5) and log₂(8). */
  standard: Object.freeze({ id: "standard", decimalSeparator: ".", listSeparator: ",", logBase: "subscript" }),
  /** Dutch school notation: 1,5, (1,5; 2,5) and ²log(8). */
  nl: Object.freeze({ id: "nl", decimalSeparator: ",", listSeparator: ";", logBase: "prescript" }),
} satisfies Record<string, NotationProfile>);

export type ProfileId = keyof typeof PROFILES;
