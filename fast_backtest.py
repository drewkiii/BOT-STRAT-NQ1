#!/usr/bin/env python3
"""
QUANTITATIVE CANDLESTICK PATTERN ANALYSIS - VECTORIZED VERSION
Fast implementation using numpy/pandas vectorization for 100k+ bar datasets.
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
np.seterr(divide='ignore', invalid='ignore')

# =============================================================================
# DATA LOADING
# =============================================================================

def load_data(filepath):
    df = pd.read_csv(filepath, sep='\t', header=0)
    df.columns = ['date', 'time', 'open', 'high', 'low', 'close', 'tickvol', 'vol', 'spread']
    df['timestamp'] = pd.to_datetime(df['date'] + ' ' + df['time'], format='%Y.%m.%d %H:%M:%S')
    
    # Candlestick components (vectorized)
    df['body'] = df['close'] - df['open']
    df['body_abs'] = np.abs(df['body'])
    df['upper_shadow'] = df['high'] - np.maximum(df['open'], df['close'])
    df['lower_shadow'] = np.minimum(df['open'], df['close']) - df['low']
    df['range'] = df['high'] - df['low']
    df['is_bullish'] = df['close'] > df['open']
    df['is_bearish'] = df['close'] < df['open']
    
    # Rolling averages
    df['avg_body'] = df['body_abs'].rolling(20, min_periods=1).mean()
    df['avg_range'] = df['range'].rolling(20, min_periods=1).mean()
    
    # Trend indicator (5-bar MA)
    df['trend_ma'] = df['close'].rolling(5, min_periods=1).mean()
    df['uptrend'] = df['close'] > df['trend_ma']
    df['downtrend'] = df['close'] < df['trend_ma']
    
    # ATR (Wilder's method)
    tr1 = df['high'] - df['low']
    tr2 = np.abs(df['high'] - df['close'].shift(1))
    tr3 = np.abs(df['low'] - df['close'].shift(1))
    df['tr'] = np.maximum(np.maximum(tr1, tr2), tr3)
    df['atr'] = df['tr'].ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    
    # Ratios (avoid division by zero)
    df['body_ratio'] = np.where(df['range'] > 0, df['body_abs'] / df['range'], 0)
    df['upper_ratio'] = np.where(df['range'] > 0, df['upper_shadow'] / df['range'], 0)
    df['lower_ratio'] = np.where(df['range'] > 0, df['lower_shadow'] / df['range'], 0)
    
    # Relative body size
    df['small_body'] = df['body_abs'] < (df['avg_body'] * 0.3)
    df['large_body'] = df['body_abs'] > (df['avg_body'] * 0.8)
    df['is_doji'] = df['body_ratio'] < 0.1
    
    return df

# =============================================================================
# VECTORIZED PATTERN DETECTION
# =============================================================================

def detect_patterns_vectorized(df):
    """Detect all patterns using vectorized operations"""
    n = len(df)
    patterns = {}
    
    # Pre-compute shifted values for multi-bar patterns
    prev1_bearish = df['is_bearish'].shift(1).fillna(False)
    prev1_bullish = df['is_bullish'].shift(1).fillna(False)
    prev1_close = df['close'].shift(1)
    prev1_open = df['open'].shift(1)
    prev1_high = df['high'].shift(1)
    prev1_low = df['low'].shift(1)
    prev1_body_abs = df['body_abs'].shift(1)
    prev1_range = df['range'].shift(1)
    prev1_large_body = df['large_body'].shift(1).fillna(False)
    
    prev2_bearish = df['is_bearish'].shift(2).fillna(False)
    prev2_bullish = df['is_bullish'].shift(2).fillna(False)
    prev2_close = df['close'].shift(2)
    prev2_open = df['open'].shift(2)
    prev2_high = df['high'].shift(2)
    prev2_low = df['low'].shift(2)
    prev2_large_body = df['large_body'].shift(2).fillna(False)
    
    # =========================================================================
    # SINGLE-BAR PATTERNS
    # =========================================================================
    
    # Hammer (downtrend, small body at top, long lower shadow)
    patterns['Hammer'] = (
        df['downtrend'] & 
        (df['body_ratio'] < 0.35) & 
        (df['lower_ratio'] >= 0.6) & 
        (df['upper_ratio'] < 0.1) &
        (df.index >= 20)
    )
    
    # Hanging Man (uptrend, same shape as hammer)
    patterns['Hanging Man'] = (
        df['uptrend'] & 
        (df['body_ratio'] < 0.35) & 
        (df['lower_ratio'] >= 0.6) & 
        (df['upper_ratio'] < 0.1) &
        (df.index >= 20)
    )
    
    # Shooting Star (uptrend, small body at bottom, long upper shadow)
    patterns['Shooting Star'] = (
        df['uptrend'] & 
        (df['body_ratio'] < 0.35) & 
        (df['upper_ratio'] >= 0.6) & 
        (df['lower_ratio'] < 0.1) &
        (df.index >= 20)
    )
    
    # Inverted Hammer (downtrend, same as shooting star shape)
    patterns['Inverted Hammer'] = (
        df['downtrend'] & 
        (df['body_ratio'] < 0.35) & 
        (df['upper_ratio'] >= 0.6) & 
        (df['lower_ratio'] < 0.1) &
        (df.index >= 20)
    )
    
    # Doji
    patterns['Doji'] = df['is_doji'] & (df.index >= 20)
    
    # Gravestone Doji (doji with long upper shadow)
    patterns['Gravestone Doji'] = (
        (df['body_ratio'] < 0.1) & 
        (df['upper_ratio'] > 0.6) & 
        (df['lower_ratio'] < 0.1) &
        (df.index >= 20)
    )
    
    # Dragonfly Doji (doji with long lower shadow)
    patterns['Dragonfly Doji'] = (
        (df['body_ratio'] < 0.1) & 
        (df['lower_ratio'] > 0.6) & 
        (df['upper_ratio'] < 0.1) &
        (df.index >= 20)
    )
    
    # Long-Legged Doji
    patterns['Long-Legged Doji'] = (
        df['is_doji'] & 
        (df['upper_ratio'] > 0.3) & 
        (df['lower_ratio'] > 0.3) &
        (df.index >= 20)
    )
    
    # Bullish Belt Hold (downtrend, bullish, opens at low)
    patterns['Bullish Belt Hold'] = (
        df['downtrend'] & 
        df['is_bullish'] & 
        df['large_body'] & 
        (df['lower_ratio'] < 0.05) &
        (df.index >= 20)
    )
    
    # Bearish Belt Hold (uptrend, bearish, opens at high)
    patterns['Bearish Belt Hold'] = (
        df['uptrend'] & 
        df['is_bearish'] & 
        df['large_body'] & 
        (df['upper_ratio'] < 0.05) &
        (df.index >= 20)
    )
    
    # =========================================================================
    # TWO-BAR PATTERNS
    # =========================================================================
    
    # Bullish Engulfing
    patterns['Bullish Engulfing'] = (
        prev1_bearish & 
        df['is_bullish'] &
        (df['open'] <= prev1_close) &
        (df['close'] >= prev1_open) &
        (df['body_abs'] > prev1_body_abs) &
        df['downtrend'] &
        (df.index >= 21)
    )
    
    # Bearish Engulfing
    patterns['Bearish Engulfing'] = (
        prev1_bullish & 
        df['is_bearish'] &
        (df['open'] >= prev1_close) &
        (df['close'] <= prev1_open) &
        (df['body_abs'] > prev1_body_abs) &
        df['uptrend'] &
        (df.index >= 21)
    )
    
    # Piercing Line
    prev1_midpoint = prev1_open - (prev1_body_abs / 2)
    patterns['Piercing Line'] = (
        prev1_bearish &
        df['is_bullish'] &
        (df['open'] < prev1_close) &
        (df['close'] > prev1_midpoint) &
        (df['close'] < prev1_open) &
        (df.index >= 21)
    )
    
    # Dark Cloud Cover
    prev1_midpoint_bull = prev1_open + (prev1_body_abs / 2)
    patterns['Dark Cloud Cover'] = (
        prev1_bullish &
        df['is_bearish'] &
        (df['open'] > prev1_close) &
        (df['close'] < prev1_midpoint_bull) &
        (df['close'] > prev1_open) &
        (df.index >= 21)
    )
    
    # Bullish Harami
    patterns['Bullish Harami'] = (
        prev1_bearish &
        prev1_large_body &
        df['is_bullish'] &
        (df['open'] > prev1_close) &
        (df['close'] < prev1_open) &
        (df['body_abs'] < prev1_body_abs * 0.5) &
        (df.index >= 21)
    )
    
    # Bearish Harami
    patterns['Bearish Harami'] = (
        prev1_bullish &
        prev1_large_body &
        df['is_bearish'] &
        (df['open'] < prev1_close) &
        (df['close'] > prev1_open) &
        (df['body_abs'] < prev1_body_abs * 0.5) &
        (df.index >= 21)
    )
    
    # Bullish Harami Cross
    patterns['Bullish Harami Cross'] = (
        prev1_bearish &
        prev1_large_body &
        df['is_doji'] &
        (df['high'] < prev1_open) &
        (df['low'] > prev1_close) &
        (df.index >= 21)
    )
    
    # Bearish Harami Cross
    patterns['Bearish Harami Cross'] = (
        prev1_bullish &
        prev1_large_body &
        df['is_doji'] &
        (df['high'] < prev1_close) &
        (df['low'] > prev1_open) &
        (df.index >= 21)
    )
    
    # Tweezers Top (same highs in uptrend)
    avg_range_2 = (df['range'] + prev1_range) / 2
    high_diff = np.abs(df['high'] - prev1_high)
    patterns['Tweezers Top'] = (
        df['uptrend'] &
        prev1_bullish &
        df['is_bearish'] &
        (high_diff / avg_range_2 < 0.05) &
        (df.index >= 21)
    )
    
    # Tweezers Bottom (same lows in downtrend)
    low_diff = np.abs(df['low'] - prev1_low)
    patterns['Tweezers Bottom'] = (
        df['downtrend'] &
        prev1_bearish &
        df['is_bullish'] &
        (low_diff / avg_range_2 < 0.05) &
        (df.index >= 21)
    )
    
    # Counterattack Lines (closes at same level)
    close_diff = np.abs(df['close'] - prev1_close)
    avg_body_2 = (df['body_abs'] + prev1_body_abs) / 2
    
    patterns['Bullish Counterattack'] = (
        prev1_bearish &
        df['is_bullish'] &
        df['large_body'] &
        prev1_large_body &
        (close_diff / avg_body_2 < 0.1) &
        (df.index >= 21)
    )
    
    patterns['Bearish Counterattack'] = (
        prev1_bullish &
        df['is_bearish'] &
        df['large_body'] &
        prev1_large_body &
        (close_diff / avg_body_2 < 0.1) &
        (df.index >= 21)
    )
    
    # Separating Lines
    open_diff = np.abs(df['open'] - prev1_open)
    
    patterns['Bullish Separating Lines'] = (
        prev1_bearish &
        df['is_bullish'] &
        (open_diff / avg_range_2 < 0.02) &
        (df.index >= 21)
    )
    
    patterns['Bearish Separating Lines'] = (
        prev1_bullish &
        df['is_bearish'] &
        (open_diff / avg_range_2 < 0.02) &
        (df.index >= 21)
    )
    
    # Meeting Lines
    patterns['Bullish Meeting Lines'] = (
        prev1_bearish &
        df['is_bullish'] &
        df['large_body'] &
        prev1_large_body &
        (close_diff / avg_body_2 < 0.05) &
        (df.index >= 21)
    )
    
    patterns['Bearish Meeting Lines'] = (
        prev1_bullish &
        df['is_bearish'] &
        df['large_body'] &
        prev1_large_body &
        (close_diff / avg_body_2 < 0.05) &
        (df.index >= 21)
    )
    
    # Homing Pigeon (two bearish, second inside)
    patterns['Homing Pigeon'] = (
        prev1_bearish &
        df['is_bearish'] &
        prev1_large_body &
        (df['open'] < prev1_open) &
        (df['close'] > prev1_close) &
        (df['body_abs'] < prev1_body_abs * 0.5) &
        (df.index >= 21)
    )
    
    # Descending Hawk (two bullish, second inside)
    patterns['Descending Hawk'] = (
        prev1_bullish &
        df['is_bullish'] &
        prev1_large_body &
        (df['open'] > prev1_open) &
        (df['close'] < prev1_close) &
        (df['body_abs'] < prev1_body_abs * 0.5) &
        (df.index >= 21)
    )
    
    # On Neck Line
    patterns['On Neck Line'] = (
        prev1_bearish &
        prev1_large_body &
        df['is_bullish'] &
        (df['open'] < prev1_low) &
        (np.abs(df['close'] - prev1_low) / prev1_range < 0.05) &
        (df.index >= 21)
    )
    
    # In Neck Line
    patterns['In Neck Line'] = (
        prev1_bearish &
        prev1_large_body &
        df['is_bullish'] &
        (df['open'] < prev1_close) &
        (df['close'] > prev1_close) &
        (df['close'] < prev1_close + prev1_body_abs * 0.3) &
        (df.index >= 21)
    )
    
    # Thrusting Line
    patterns['Thrusting Line'] = (
        prev1_bearish &
        prev1_large_body &
        df['is_bullish'] &
        (df['open'] < prev1_close) &
        (df['close'] > prev1_close) &
        (df['close'] < prev1_close + prev1_body_abs * 0.5) &
        (df.index >= 21)
    )
    
    # =========================================================================
    # THREE-BAR PATTERNS
    # =========================================================================
    
    prev1_small = df['small_body'].shift(1).fillna(False)
    
    # Morning Star
    patterns['Morning Star'] = (
        prev2_bearish &
        prev2_large_body &
        prev1_small &
        df['is_bullish'] &
        df['large_body'] &
        (df['close'] > (prev2_open + prev2_close) / 2) &
        (df.index >= 22)
    )
    
    # Evening Star
    patterns['Evening Star'] = (
        prev2_bullish &
        prev2_large_body &
        prev1_small &
        df['is_bearish'] &
        df['large_body'] &
        (df['close'] < (prev2_open + prev2_close) / 2) &
        (df.index >= 22)
    )
    
    # Three Inside Up
    patterns['Three Inside Up'] = (
        prev2_bearish &
        prev2_large_body &
        df['is_bullish'].shift(1).fillna(False) &
        (prev1_open > prev2_close) &
        (prev1_close < prev2_open) &
        df['is_bullish'] &
        (df['close'] > prev2_open) &
        (df.index >= 22)
    )
    
    # Three Inside Down
    patterns['Three Inside Down'] = (
        prev2_bullish &
        prev2_large_body &
        df['is_bearish'].shift(1).fillna(False) &
        (prev1_open < prev2_close) &
        (prev1_close > prev2_open) &
        df['is_bearish'] &
        (df['close'] < prev2_open) &
        (df.index >= 22)
    )
    
    # Three Outside Up (engulfing + confirmation)
    patterns['Three Outside Up'] = (
        prev2_bearish &
        df['is_bullish'].shift(1).fillna(False) &
        (prev1_open <= prev2_close) &
        (prev1_close >= prev2_open) &
        df['is_bullish'] &
        (df['close'] > prev1_close) &
        (df.index >= 22)
    )
    
    # Three Outside Down
    patterns['Three Outside Down'] = (
        prev2_bullish &
        df['is_bearish'].shift(1).fillna(False) &
        (prev1_open >= prev2_close) &
        (prev1_close <= prev2_open) &
        df['is_bearish'] &
        (df['close'] < prev1_close) &
        (df.index >= 22)
    )
    
    # Three White Soldiers
    prev3_close = df['close'].shift(3)
    prev3_open = df['open'].shift(3)
    prev3_bullish = df['is_bullish'].shift(3).fillna(False)
    
    patterns['Three White Soldiers'] = (
        prev2_bullish &
        prev1_bullish.shift(-1).fillna(False) &  # This is actually prev1
        df['is_bullish'] &
        (prev1_close > prev2_close) &
        (df['close'] > prev1_close) &
        (prev1_open > prev2_open) &
        (df['open'] > prev1_open) &
        (prev1_open < prev2_close) &
        (df['open'] < prev1_close) &
        (df.index >= 22)
    )
    
    # Three Black Crows
    patterns['Three Black Crows'] = (
        prev2_bearish &
        df['is_bearish'].shift(1).fillna(False) &
        df['is_bearish'] &
        (prev1_close < prev2_close) &
        (df['close'] < prev1_close) &
        (prev1_open < prev2_open) &
        (df['open'] < prev1_open) &
        (prev1_open > prev2_close) &
        (df['open'] > prev1_close) &
        (df.index >= 22)
    )
    
    # Upside Tasuki Gap
    patterns['Upside Tasuki Gap'] = (
        prev2_bullish &
        df['is_bullish'].shift(1).fillna(False) &
        df['is_bearish'] &
        (prev1_open > prev2_close) &  # Gap up
        (df['open'] < prev1_close) &
        (df['close'] > prev2_close) &
        (df.index >= 22)
    )
    
    # Downside Tasuki Gap
    patterns['Downside Tasuki Gap'] = (
        prev2_bearish &
        df['is_bearish'].shift(1).fillna(False) &
        df['is_bullish'] &
        (prev1_open < prev2_close) &  # Gap down
        (df['open'] > prev1_close) &
        (df['close'] < prev2_close) &
        (df.index >= 22)
    )
    
    # Abandoned Baby patterns (rare - require gaps)
    prev1_is_doji = df['is_doji'].shift(1).fillna(False)
    
    patterns['Bullish Abandoned Baby'] = (
        prev2_bearish &
        prev1_is_doji &
        df['is_bullish'] &
        (prev1_high < prev2_low) &  # Gap down
        (prev1_high < df['low']) &  # Gap up
        (df.index >= 22)
    )
    
    patterns['Bearish Abandoned Baby'] = (
        prev2_bullish &
        prev1_is_doji &
        df['is_bearish'] &
        (prev1_low > prev2_high) &  # Gap up
        (prev1_low > df['high']) &  # Gap down
        (df.index >= 22)
    )
    
    # Kicking patterns (marubozu)
    prev1_marubozu_bear = (
        df['is_bearish'].shift(1).fillna(False) &
        (df['upper_ratio'].shift(1).fillna(1) < 0.02) &
        (df['lower_ratio'].shift(1).fillna(1) < 0.02)
    )
    prev1_marubozu_bull = (
        df['is_bullish'].shift(1).fillna(False) &
        (df['upper_ratio'].shift(1).fillna(1) < 0.02) &
        (df['lower_ratio'].shift(1).fillna(1) < 0.02)
    )
    curr_marubozu_bull = (
        df['is_bullish'] &
        (df['upper_ratio'] < 0.02) &
        (df['lower_ratio'] < 0.02)
    )
    curr_marubozu_bear = (
        df['is_bearish'] &
        (df['upper_ratio'] < 0.02) &
        (df['lower_ratio'] < 0.02)
    )
    
    patterns['Bullish Kicking'] = (
        prev1_marubozu_bear &
        curr_marubozu_bull &
        (df['open'] > prev1_open) &
        (df.index >= 21)
    )
    
    patterns['Bearish Kicking'] = (
        prev1_marubozu_bull &
        curr_marubozu_bear &
        (df['open'] < prev1_open) &
        (df.index >= 21)
    )
    
    # Add remaining patterns as empty (complex multi-bar, rare)
    for p in ['Rising Three Methods', 'Falling Three Methods', 'Mat Hold', 
              'Ladder Bottom', 'Ladder Top']:
        patterns[p] = pd.Series(False, index=df.index)
    
    return patterns

# =============================================================================
# BACKTEST ENGINE
# =============================================================================

def backtest_pattern(df, pattern_mask, pattern_name, direction_func):
    """Backtest a pattern with vectorized trade simulation"""
    
    signal_indices = df.index[pattern_mask].tolist()
    if not signal_indices:
        return {'pattern': pattern_name, 'total_signals': 0, 'trades': [], 'metrics': empty_metrics()}
    
    trades = []
    last_exit = -1
    
    for sig_idx in signal_indices:
        entry_idx = sig_idx + 1
        
        if entry_idx >= len(df) - 1 or entry_idx <= last_exit:
            continue
        
        entry_row = df.iloc[entry_idx]
        atr = entry_row['atr']
        
        if pd.isna(atr) or atr <= 0:
            continue
        
        direction = direction_func(df, sig_idx)
        entry_price = entry_row['close']
        
        # TP = 2*ATR, SL = 1*ATR
        if direction == 'long':
            tp = entry_price + 2 * atr
            sl = entry_price - 1 * atr
        else:
            tp = entry_price - 2 * atr
            sl = entry_price + 1 * atr
        
        # Simulate trade (max 500 bars)
        for i in range(entry_idx + 1, min(entry_idx + 500, len(df))):
            bar = df.iloc[i]
            
            if direction == 'long':
                if bar['low'] <= sl:
                    pnl = sl - entry_price
                    result = 'loss'
                    exit_idx = i
                    break
                if bar['high'] >= tp:
                    pnl = tp - entry_price
                    result = 'win'
                    exit_idx = i
                    break
            else:
                if bar['high'] >= sl:
                    pnl = entry_price - sl
                    result = 'loss'
                    exit_idx = i
                    break
                if bar['low'] <= tp:
                    pnl = entry_price - tp
                    result = 'win'
                    exit_idx = i
                    break
        else:
            continue  # Trade didn't close
        
        trades.append({
            'entry_idx': entry_idx,
            'exit_idx': exit_idx,
            'entry_price': entry_price,
            'pnl': pnl,
            'pnl_pct': pnl / entry_price * 100,
            'result': result,
            'direction': direction,
            'holding_bars': exit_idx - entry_idx,
            'entry_time': entry_row['timestamp'],
            'exit_time': bar['timestamp']
        })
        last_exit = exit_idx
    
    return {
        'pattern': pattern_name,
        'total_signals': len(signal_indices),
        'trades': trades,
        'metrics': calculate_metrics(trades, len(df))
    }

def empty_metrics():
    return {
        'total_trades': 0, 'wins': 0, 'losses': 0, 'win_rate': 0,
        'profit_factor': 0, 'expectancy_pct': 0, 'max_drawdown': 0,
        'sharpe': 0, 'avg_holding_bars': 0, 'signal_frequency': 0
    }

def calculate_metrics(trades, total_bars):
    if not trades:
        return empty_metrics()
    
    n = len(trades)
    wins = [t for t in trades if t['result'] == 'win']
    losses = [t for t in trades if t['result'] == 'loss']
    
    win_rate = len(wins) / n * 100
    
    gross_profit = sum(t['pnl'] for t in wins)
    gross_loss = abs(sum(t['pnl'] for t in losses))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else (gross_profit if gross_profit > 0 else 0)
    
    pnl_pcts = [t['pnl_pct'] for t in trades]
    expectancy = np.mean(pnl_pcts)
    
    # Equity curve and drawdown
    equity = np.cumsum([0] + pnl_pcts)
    peak = np.maximum.accumulate(equity)
    drawdown = peak - equity
    max_dd = drawdown.max()
    
    # Sharpe (annualized for 1-min bars: sqrt(525600))
    returns = np.diff(equity)
    sharpe = np.mean(returns) / np.std(returns) * np.sqrt(525600) if len(returns) > 1 and np.std(returns) > 0 else 0
    
    return {
        'total_trades': n,
        'wins': len(wins),
        'losses': len(losses),
        'win_rate': win_rate,
        'profit_factor': profit_factor,
        'expectancy_pct': expectancy,
        'max_drawdown': max_dd,
        'sharpe': sharpe,
        'avg_holding_bars': np.mean([t['holding_bars'] for t in trades]),
        'signal_frequency': n / total_bars * 100
    }

# =============================================================================
# DIRECTION FUNCTIONS
# =============================================================================

def long_direction(df, idx): return 'long'
def short_direction(df, idx): return 'short'
def trend_direction(df, idx):
    return 'short' if df.iloc[idx]['uptrend'] else 'long'

PATTERN_DIRECTIONS = {
    'Hammer': long_direction,
    'Inverted Hammer': long_direction,
    'Dragonfly Doji': long_direction,
    'Bullish Engulfing': long_direction,
    'Piercing Line': long_direction,
    'Bullish Harami': long_direction,
    'Bullish Harami Cross': long_direction,
    'Tweezers Bottom': long_direction,
    'Morning Star': long_direction,
    'Three Inside Up': long_direction,
    'Three Outside Up': long_direction,
    'Three White Soldiers': long_direction,
    'Bullish Abandoned Baby': long_direction,
    'Bullish Counterattack': long_direction,
    'Bullish Belt Hold': long_direction,
    'Bullish Separating Lines': long_direction,
    'Bullish Meeting Lines': long_direction,
    'Bullish Kicking': long_direction,
    'Homing Pigeon': long_direction,
    'Upside Tasuki Gap': long_direction,
    'Ladder Bottom': long_direction,
    'Rising Three Methods': long_direction,
    'Mat Hold': long_direction,
    
    'Hanging Man': short_direction,
    'Shooting Star': short_direction,
    'Gravestone Doji': short_direction,
    'Bearish Engulfing': short_direction,
    'Dark Cloud Cover': short_direction,
    'Bearish Harami': short_direction,
    'Bearish Harami Cross': short_direction,
    'Tweezers Top': short_direction,
    'Evening Star': short_direction,
    'Three Inside Down': short_direction,
    'Three Outside Down': short_direction,
    'Three Black Crows': short_direction,
    'Bearish Abandoned Baby': short_direction,
    'Bearish Counterattack': short_direction,
    'Bearish Belt Hold': short_direction,
    'Bearish Separating Lines': short_direction,
    'Bearish Meeting Lines': short_direction,
    'Bearish Kicking': short_direction,
    'Descending Hawk': short_direction,
    'Downside Tasuki Gap': short_direction,
    'Ladder Top': short_direction,
    'Falling Three Methods': short_direction,
    'On Neck Line': short_direction,
    'In Neck Line': short_direction,
    'Thrusting Line': short_direction,
    
    'Doji': trend_direction,
    'Long-Legged Doji': trend_direction,
}

# =============================================================================
# MAIN
# =============================================================================

def main():
    print("Loading data...")
    df = load_data(r"c:\Users\Andres\Downloads\NAS100_M1_202509262137_202601121527.csv")
    print(f"Loaded {len(df):,} bars")
    
    print("\n" + "="*80)
    print("         QUANTITATIVE CANDLESTICK PATTERN ANALYSIS REPORT")
    print("="*80)
    
    print("\n[1] DATA INSPECTION SUMMARY")
    print("-" * 40)
    print(f"    Asset: NAS100 (NASDAQ 100 Index)")
    print(f"    Timeframe: 1 Minute (M1)")
    print(f"    Date Range: {df['timestamp'].min().strftime('%Y-%m-%d')} to {df['timestamp'].max().strftime('%Y-%m-%d')}")
    print(f"    Total Bars: {len(df):,}")
    print(f"    Price Range: {df['low'].min():.2f} - {df['high'].max():.2f}")
    print(f"    Avg ATR(14): {df['atr'].mean():.2f} points")
    
    print("\nDetecting patterns (vectorized)...")
    patterns = detect_patterns_vectorized(df)
    
    for name, mask in patterns.items():
        count = mask.sum()
        if count > 0:
            print(f"  {name}: {count:,} signals")
    
    print("\nBacktesting patterns...")
    results = []
    
    for name, mask in patterns.items():
        if name not in PATTERN_DIRECTIONS:
            continue
        dir_func = PATTERN_DIRECTIONS[name]
        result = backtest_pattern(df, mask, name, dir_func)
        results.append(result)
        m = result['metrics']
        if m['total_trades'] > 0:
            print(f"  {name}: {m['total_trades']} trades, WR: {m['win_rate']:.1f}%, PF: {m['profit_factor']:.2f}")
    
    # Sort by profit factor
    results.sort(key=lambda x: (x['metrics']['profit_factor'], x['metrics']['win_rate']), reverse=True)
    
    print("\n" + "="*80)
    print("[2] PATTERN RANKING TABLE")
    print("="*80)
    print(f"{'Rank':<5} {'Pattern':<28} {'Signals':<8} {'Trades':<7} {'WinRate':<9} {'PF':<8} {'Expect%':<10} {'MaxDD%':<8} {'Sharpe':<8}")
    print("-" * 100)
    
    for rank, r in enumerate(results, 1):
        m = r['metrics']
        print(f"{rank:<5} {r['pattern']:<28} {r['total_signals']:<8} {m['total_trades']:<7} "
              f"{m['win_rate']:>6.1f}% {m['profit_factor']:>7.2f} {m['expectancy_pct']:>8.3f}% "
              f"{m['max_drawdown']:>7.2f}% {m['sharpe']:>7.2f}")
    
    # Top 3 detailed
    print("\n" + "="*80)
    print("[3] TOP 3 PATTERNS DETAILED ANALYSIS")
    print("="*80)
    
    top_3 = [r for r in results if r['metrics']['total_trades'] > 0][:3]
    
    for i, r in enumerate(top_3, 1):
        m = r['metrics']
        print(f"\n--- TOP {i}: {r['pattern']} ---")
        print(f"  Signals: {r['total_signals']} | Trades: {m['total_trades']} | Win Rate: {m['win_rate']:.1f}%")
        print(f"  Profit Factor: {m['profit_factor']:.2f} | Expectancy: {m['expectancy_pct']:.3f}%")
        print(f"  Max Drawdown: {m['max_drawdown']:.2f}% | Sharpe: {m['sharpe']:.2f}")
        
        if r['trades']:
            print(f"\n  First 10 trades:")
            print(f"  {'#':<3} {'Entry Time':<18} {'Dir':<6} {'Entry':<11} {'P&L%':<9} {'Result':<6} {'Bars':<5}")
            for j, t in enumerate(r['trades'][:10], 1):
                etime = t['entry_time'].strftime('%Y-%m-%d %H:%M')
                print(f"  {j:<3} {etime:<18} {t['direction']:<6} {t['entry_price']:<11.2f} "
                      f"{t['pnl_pct']:<9.3f} {t['result']:<6} {t['holding_bars']:<5}")
            
            best = max(r['trades'], key=lambda x: x['pnl'])
            worst = min(r['trades'], key=lambda x: x['pnl'])
            print(f"\n  Best: {best['entry_time'].strftime('%Y-%m-%d %H:%M')}, +{best['pnl']:.2f} ({best['pnl_pct']:.3f}%)")
            print(f"  Worst: {worst['entry_time'].strftime('%Y-%m-%d %H:%M')}, {worst['pnl']:.2f} ({worst['pnl_pct']:.3f}%)")
        
        # Recommendation
        if m['profit_factor'] >= 1.5 and m['win_rate'] >= 50 and m['total_trades'] >= 20:
            rec = "[OK] Systematically trade"
        elif m['profit_factor'] >= 1.0 and m['total_trades'] >= 10:
            rec = "[!] Use with caution"
        else:
            rec = "[X] Avoid"
        print(f"\n  Recommendation: {rec}")
    
    # Executive summary
    print("\n" + "="*80)
    print("[4] EXECUTIVE SUMMARY")
    print("="*80)
    
    viable = [r for r in results if r['metrics']['total_trades'] >= 10 and r['metrics']['profit_factor'] > 1]
    losing = [r for r in results if r['metrics']['total_trades'] >= 10 and r['metrics']['profit_factor'] < 0.8]
    
    if top_3:
        best = top_3[0]
        print(f"\n• Most Robust: {best['pattern']} (PF: {best['metrics']['profit_factor']:.2f}, "
              f"WR: {best['metrics']['win_rate']:.1f}%, {best['metrics']['total_trades']} trades)")
    
    if losing:
        print(f"• Avoid: {', '.join([r['pattern'] for r in losing[:3]])}")
    
    print(f"• Viable Patterns (PF>1, 10+ trades): {len(viable)}")
    
    print("\n" + "="*80)
    print("OPTIONAL DEEP DIVES:")
    print("  A - Daily breakdown    B - TP/SL optimization    C - Prop firm simulation")
    print("  D - Plotly visualizer  E - Pine Script export    F - Worst-case analysis")
    print("="*80)

if __name__ == "__main__":
    main()
