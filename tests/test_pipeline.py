import unittest
import numpy as np
import pandas as pd
from run import metrics_reg, bootstrap_mae
class TestMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        m=metrics_reg([1,2,3],[1,2,3])
        self.assertEqual(m["mae"],0)
        self.assertEqual(m["r2"],1)
    def test_bootstrap_is_reproducible(self):
        a=bootstrap_mae([1,2,3],[1,1,1],n=20)
        self.assertEqual(a,bootstrap_mae([1,2,3],[1,1,1],n=20))
        self.assertLessEqual(a[0],a[1])
    def test_lag_uses_past_data_only(self):
        from run import lag_features
        df=pd.DataFrame({"dteday":pd.date_range("2020-01-01",periods=15),"cnt":np.arange(15),"holiday":0,"workingday":1})
        z,f=lag_features(df)
        self.assertEqual(z.iloc[0]["lag1"],6)
        self.assertEqual(z.iloc[0]["lag7"],0)
        self.assertNotIn("cnt",f)
if __name__=="__main__":
    unittest.main()
