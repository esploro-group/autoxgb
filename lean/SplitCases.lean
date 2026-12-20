import Lean.Data.Json
import AutoxgbSplits.RowSplit

open Lean AutoxgbSplits

private def specCase (n k : Nat) (s : Option Nat) (g : Nat) (e : Bool) : Json := Id.run do
  let (folds, err) := match split n k s g e with
    | .error msg => (Json.null, toJson msg)
    | .ok fs => (toJson (fs.map fun f => [f.trainStart, f.trainEnd, f.testStart, f.testEnd]), Json.null)
  return Json.mkObj [("n", toJson n), ("nSplits", toJson k), ("testSize", toJson s),
    ("gap", toJson g), ("expanding", toJson e), ("folds", folds), ("error", err)]

def main : IO Unit := do
  let mut cases := #[]
  for n in [10:61] do
    for k in [2:5] do
      for g in [0:4] do
        for e in [false, true] do
          for s in [none, some 1, some 5] do
            cases := cases.push (specCase n k s g e)
  IO.println (Json.arr cases).compress
