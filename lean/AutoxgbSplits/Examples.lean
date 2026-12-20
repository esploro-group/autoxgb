import AutoxgbSplits.RowSplit
open AutoxgbSplits

-- test_time_series_splitter_basic (100 rows, three expanding folds).
example : (split 100 3 none 0 true).toOption =
    some [⟨0,25,25,50⟩, ⟨0,50,50,75⟩, ⟨0,75,75,100⟩] := by decide

-- test_time_series_splitter_with_gap (200 rows, gap 10).
example : (split 200 3 none 10 true).toOption =
    some [⟨0,64,74,116⟩, ⟨0,106,116,158⟩, ⟨0,148,158,200⟩] := by decide

-- test_time_series_splitter_insufficient_data
example : (split 10 10 (some 5) 0 true).toOption = none := by decide
