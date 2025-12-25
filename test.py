import unittest
import pandas as pd
import numpy as np
from functions import (
    moving_average, exponential_moving_average, relative_strength_index,
    standard_deviation, bollinger_bands, macd, stochastic_oscillator,
    average_directional_index, rate_of_change, calc_technical_indicators,
    train_random_forest
)

class TestFunctions(unittest.TestCase):
    def setUp(self):
        # Create synthetic data
        dates = pd.date_range(start='2023-01-01', periods=100)
        self.close = pd.Series(np.random.randn(100) + 100, index=dates, name='Close')
        self.high = self.close + 2
        self.low = self.close - 2
        self.open = self.close - 1

        self.data_dict = {
            'Close': pd.DataFrame({'AAPL': self.close, 'MSFT': self.close + 10}),
            'High': pd.DataFrame({'AAPL': self.high, 'MSFT': self.high + 10}),
            'Low': pd.DataFrame({'AAPL': self.low, 'MSFT': self.low + 10}),
            'Open': pd.DataFrame({'AAPL': self.open, 'MSFT': self.open + 10})
        }

        tuples = []
        for col_name in ['Close', 'High', 'Low', 'Open']:
            for ticker in ['AAPL', 'MSFT']:
                tuples.append((col_name, ticker))

        index = pd.MultiIndex.from_tuples(tuples, names=['Price', 'Ticker'])
        data_combined = pd.concat([
            self.data_dict['Close']['AAPL'], self.data_dict['Close']['MSFT'],
            self.data_dict['High']['AAPL'], self.data_dict['High']['MSFT'],
            self.data_dict['Low']['AAPL'], self.data_dict['Low']['MSFT'],
            self.data_dict['Open']['AAPL'], self.data_dict['Open']['MSFT']
        ], axis=1)
        data_combined.columns = index
        self.data_combined = data_combined

    def test_moving_average(self):
        ma = moving_average(self.close, window=5)
        self.assertIsInstance(ma, pd.Series)
        self.assertTrue(pd.isna(ma.iloc[3]))
        self.assertFalse(pd.isna(ma.iloc[4]))

    def test_calc_technical_indicators_range_bug(self):
        # Test if the last column is processed.
        dates = pd.date_range(start='2023-01-01', periods=50)
        close = pd.Series(np.random.randn(50) + 100, index=dates)

        # Create minimal OHLC for T1 so it runs
        tuples = [('Close', 'T1'), ('High', 'T1'), ('Low', 'T1'), ('Open', 'T1'), ('NewField', 'T1')]
        data = pd.DataFrame(np.random.randn(50, 5), columns=pd.MultiIndex.from_tuples(tuples))

        result = calc_technical_indicators(data)

        # If bug exists, 'NewField' is skipped (since it's the last column).
        self.assertIn('NewField', result['T1'])

    def test_calc_technical_indicators_structure(self):
        result = calc_technical_indicators(self.data_combined)
        self.assertIn('AAPL', result)
        self.assertIn('RSI', result['AAPL'])
        self.assertIn('Target', result['AAPL'])

        # Check shapes
        # Target should drop last row.
        # Input 100 rows. Target should be 99.
        self.assertEqual(len(result['AAPL']['Target']), 99)

    def test_train_random_forest(self):
        # Create a dataframe with features and Target
        df = pd.DataFrame({
            'Feat1': np.random.randn(50),
            'Feat2': np.random.randn(50),
            'Target': np.random.randint(0, 2, 50)
        })

        # Test default behavior
        rf = train_random_forest(df)
        self.assertIsNotNone(rf)

        # Test with metrics printing
        rf = train_random_forest(df, print_metrics=True)
        self.assertIsNotNone(rf)

if __name__ == '__main__':
    unittest.main()
