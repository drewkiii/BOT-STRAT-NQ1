#!/usr/bin/env python3
"""
================================================================================
OPTION C: PROP FIRM SIMULATION
================================================================================
Simulates trading the top candlestick patterns under prop firm rules:
- FTMO Challenge (100K account)
- Topstep (150K account)  
- Apex Trader Funding (150K account)
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# PROP FIRM RULES
# =============================================================================

PROP_FIRMS = {
    'FTMO_100K': {
        'name': 'FTMO Challenge 100K',
        'account_size': 100000,
        'daily_loss_limit': 5000,      # 5% of account
        'max_drawdown': 10000,          # 10% of account
        'profit_target': 10000,         # 10% for challenge
        'min_trading_days': 4,
        'max_trading_days': 30,
        'contract_value': 20,           # $20 per point NAS100
    },
    'TOPSTEP_150K': {
        'name': 'Topstep 150K',
        'account_size': 150000,
        'daily_loss_limit': 4500,       # $4,500
        'max_drawdown': 5000,           # $5,000 trailing
        'profit_target': 9000,          # $9,000
        'min_trading_days': 5,
        'max_trading_days': None,       # No limit
        'contract_value': 20,
    },
    'APEX_150K': {
        'name': 'Apex Trader Funding 150K',
        'account_size': 150000,
        'daily_loss_limit': 3750,       # 2.5% of account
        'max_drawdown': 7500,           # 5% trailing
        'profit_target': 9000,          # $9,000
        'min_trading_days': 7,
        'max_trading_days': None,
        'contract_value': 20,
    }
}

# =============================================================================
# DATA LOADING (same as fast_backtest.py)
# =============================================================================

def load_data(filepath):
    df = pd.read_csv(filepath, sep='\t', header=0)
    df.columns = ['date', 'time', 'open', 'high', 'low', 'close', 'tickvol', 'vol', 'spread']
    df['timestamp'] = pd.to_datetime(df['date'] + ' ' + df['time'], format='%Y.%m.%d %H:%M:%S')
    df['trading_day'] = df['timestamp'].dt.date
    
    # Candlestick components
    df['body'] = df['close'] - df['open']
    df['body_abs'] = np.abs(df['body'])
    df['upper_shadow'] = df['high'] - np.maximum(df['open'], df['close'])
    df['lower_shadow'] = np.minimum(df['open'], df['close']) - df['low']
    df['range'] = df['high'] - df['low']
    df['is_bullish'] = df['close'] > df['open']
    df['is_bearish'] = df['close'] < df['open']
    
    df['avg_body'] = df['body_abs'].rolling(20, min_periods=1).mean()
    df['trend_ma'] = df['close'].rolling(5, min_periods=1).mean()
    df['uptrend'] = df['close'] > df['trend_ma']
    df['downtrend'] = df['close'] < df['trend_ma']
    
    # ATR
    tr1 = df['high'] - df['low']
    tr2 = np.abs(df['high'] - df['close'].shift(1))
    tr3 = np.abs(df['low'] - df['close'].shift(1))
    df['tr'] = np.maximum(np.maximum(tr1, tr2), tr3)
    df['atr'] = df['tr'].ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    
    df['body_ratio'] = np.where(df['range'] > 0, df['body_abs'] / df['range'], 0)
    df['upper_ratio'] = np.where(df['range'] > 0, df['upper_shadow'] / df['range'], 0)
    df['lower_ratio'] = np.where(df['range'] > 0, df['lower_shadow'] / df['range'], 0)
    df['small_body'] = df['body_abs'] < (df['avg_body'] * 0.3)
    df['large_body'] = df['body_abs'] > (df['avg_body'] * 0.8)
    df['is_doji'] = df['body_ratio'] < 0.1
    
    return df

# =============================================================================
# PATTERN DETECTION (TOP PATTERNS ONLY)
# =============================================================================

def detect_top_patterns(df):
    """Detect only the top performing patterns"""
    patterns = {}
    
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
    
    # Bullish Harami Cross (PF: 1.60)
    patterns['Bullish Harami Cross'] = {
        'mask': (
            prev1_bearish & prev1_large_body & df['is_doji'] &
            (df['high'] < prev1_open) & (df['low'] > prev1_close) & (df.index >= 21)
        ),
        'direction': 'long'
    }
    
    # Bearish Harami Cross (PF: 1.41)
    patterns['Bearish Harami Cross'] = {
        'mask': (
            prev1_bullish & prev1_large_body & df['is_doji'] &
            (df['high'] < prev1_close) & (df['low'] > prev1_open) & (df.index >= 21)
        ),
        'direction': 'short'
    }
    
    # Homing Pigeon (PF: 1.20)
    patterns['Homing Pigeon'] = {
        'mask': (
            prev1_bearish & df['is_bearish'] & prev1_large_body &
            (df['open'] < prev1_open) & (df['close'] > prev1_close) &
            (df['body_abs'] < prev1_body_abs * 0.5) & (df.index >= 21)
        ),
        'direction': 'long'
    }
    
    # Bullish Separating Lines (PF: 1.15)
    avg_range_2 = (df['range'] + prev1_range) / 2
    open_diff = np.abs(df['open'] - prev1_open)
    patterns['Bullish Separating Lines'] = {
        'mask': (
            prev1_bearish & df['is_bullish'] &
            (open_diff / avg_range_2 < 0.02) & (df.index >= 21)
        ),
        'direction': 'long'
    }
    
    # Tweezers Bottom (PF: 1.10)
    low_diff = np.abs(df['low'] - prev1_low)
    patterns['Tweezers Bottom'] = {
        'mask': (
            df['downtrend'] & prev1_bearish & df['is_bullish'] &
            (low_diff / avg_range_2 < 0.05) & (df.index >= 21)
        ),
        'direction': 'long'
    }
    
    # Three Outside Up (PF: 1.10)
    patterns['Three Outside Up'] = {
        'mask': (
            prev2_bearish &
            df['is_bullish'].shift(1).fillna(False) &
            (prev1_open <= prev2_close) & (prev1_close >= prev2_open) &
            df['is_bullish'] & (df['close'] > prev1_close) & (df.index >= 22)
        ),
        'direction': 'long'
    }
    
    # Tweezers Top (PF: 1.09)
    high_diff = np.abs(df['high'] - prev1_high)
    patterns['Tweezers Top'] = {
        'mask': (
            df['uptrend'] & prev1_bullish & df['is_bearish'] &
            (high_diff / avg_range_2 < 0.05) & (df.index >= 21)
        ),
        'direction': 'short'
    }
    
    # Dark Cloud Cover (PF: 1.06)
    prev1_midpoint = prev1_open + (prev1_body_abs / 2)
    patterns['Dark Cloud Cover'] = {
        'mask': (
            prev1_bullish & df['is_bearish'] &
            (df['open'] > prev1_close) &
            (df['close'] < prev1_midpoint) & (df['close'] > prev1_open) & (df.index >= 21)
        ),
        'direction': 'short'
    }
    
    return patterns

# =============================================================================
# PROP FIRM SIMULATOR
# =============================================================================

class PropFirmSimulator:
    def __init__(self, df, firm_rules, patterns, contracts=1):
        self.df = df
        self.rules = firm_rules
        self.patterns = patterns
        self.contracts = contracts
        self.point_value = firm_rules['contract_value'] * contracts
        
    def run_simulation(self):
        """Run complete prop firm simulation"""
        
        # Collect all signals with priorities
        all_signals = []
        for pattern_name, pattern_data in self.patterns.items():
            signal_indices = self.df.index[pattern_data['mask']].tolist()
            for idx in signal_indices:
                all_signals.append({
                    'idx': idx,
                    'pattern': pattern_name,
                    'direction': pattern_data['direction'],
                    'timestamp': self.df.iloc[idx]['timestamp']
                })
        
        # Sort by timestamp
        all_signals.sort(key=lambda x: x['idx'])
        
        # Initialize tracking
        account_balance = self.rules['account_size']
        peak_balance = account_balance
        daily_pnl = 0
        current_day = None
        trading_days = set()
        
        trades = []
        daily_results = []
        last_exit_idx = -1
        
        passed = None
        fail_reason = None
        
        for signal in all_signals:
            entry_idx = signal['idx'] + 1
            
            if entry_idx >= len(self.df) - 1 or entry_idx <= last_exit_idx:
                continue
            
            entry_row = self.df.iloc[entry_idx]
            trade_day = entry_row['trading_day']
            
            # Check if new day
            if trade_day != current_day:
                if current_day is not None:
                    daily_results.append({
                        'date': current_day,
                        'pnl': daily_pnl,
                        'balance': account_balance
                    })
                current_day = trade_day
                daily_pnl = 0
            
            atr = entry_row['atr']
            if pd.isna(atr) or atr <= 0:
                continue
            
            entry_price = entry_row['close']
            direction = signal['direction']
            
            # TP = 2*ATR, SL = 1*ATR
            if direction == 'long':
                tp = entry_price + 2 * atr
                sl = entry_price - 1 * atr
            else:
                tp = entry_price - 2 * atr
                sl = entry_price + 1 * atr
            
            # Simulate trade
            for i in range(entry_idx + 1, min(entry_idx + 500, len(self.df))):
                bar = self.df.iloc[i]
                
                if direction == 'long':
                    if bar['low'] <= sl:
                        pnl_points = sl - entry_price
                        result = 'loss'
                        exit_idx = i
                        break
                    if bar['high'] >= tp:
                        pnl_points = tp - entry_price
                        result = 'win'
                        exit_idx = i
                        break
                else:
                    if bar['high'] >= sl:
                        pnl_points = entry_price - sl
                        result = 'loss'
                        exit_idx = i
                        break
                    if bar['low'] <= tp:
                        pnl_points = entry_price - tp
                        result = 'win'
                        exit_idx = i
                        break
            else:
                continue
            
            # Calculate P&L in dollars
            pnl_dollars = pnl_points * self.point_value
            account_balance += pnl_dollars
            daily_pnl += pnl_dollars
            trading_days.add(trade_day)
            
            trades.append({
                'entry_time': entry_row['timestamp'],
                'exit_time': self.df.iloc[exit_idx]['timestamp'],
                'pattern': signal['pattern'],
                'direction': direction,
                'entry_price': entry_price,
                'pnl_points': pnl_points,
                'pnl_dollars': pnl_dollars,
                'result': result,
                'balance': account_balance,
                'daily_pnl': daily_pnl
            })
            
            last_exit_idx = exit_idx
            
            # Update peak (for trailing drawdown)
            if account_balance > peak_balance:
                peak_balance = account_balance
            
            # Check daily loss limit
            if -daily_pnl >= self.rules['daily_loss_limit']:
                passed = False
                fail_reason = f"Daily loss limit hit: ${-daily_pnl:.2f} >= ${self.rules['daily_loss_limit']}"
                break
            
            # Check max drawdown
            drawdown = peak_balance - account_balance
            if drawdown >= self.rules['max_drawdown']:
                passed = False
                fail_reason = f"Max drawdown hit: ${drawdown:.2f} >= ${self.rules['max_drawdown']}"
                break
            
            # Check profit target
            profit = account_balance - self.rules['account_size']
            if profit >= self.rules['profit_target']:
                if len(trading_days) >= self.rules['min_trading_days']:
                    passed = True
                    fail_reason = f"PASSED! Profit target reached: ${profit:.2f}"
                    break
        
        # Final daily result
        if current_day is not None:
            daily_results.append({
                'date': current_day,
                'pnl': daily_pnl,
                'balance': account_balance
            })
        
        # Final check
        if passed is None:
            profit = account_balance - self.rules['account_size']
            if profit >= self.rules['profit_target'] and len(trading_days) >= self.rules['min_trading_days']:
                passed = True
                fail_reason = f"PASSED! Profit: ${profit:.2f}"
            else:
                passed = False
                fail_reason = f"Did not reach profit target. Final P&L: ${profit:.2f}"
        
        return {
            'firm': self.rules['name'],
            'trades': trades,
            'daily_results': daily_results,
            'trading_days': len(trading_days),
            'final_balance': account_balance,
            'final_pnl': account_balance - self.rules['account_size'],
            'peak_balance': peak_balance,
            'max_drawdown': peak_balance - min(t['balance'] for t in trades) if trades else 0,
            'passed': passed,
            'result_message': fail_reason,
            'total_trades': len(trades),
            'wins': sum(1 for t in trades if t['result'] == 'win'),
            'contracts': self.contracts
        }

# =============================================================================
# MAIN
# =============================================================================

def main():
    print("="*80)
    print("         OPTION C: PROP FIRM SIMULATION")
    print("="*80)
    
    print("\nLoading data...")
    df = load_data(r"c:\Users\Andres\Downloads\NAS100_M1_202509262137_202601121527.csv")
    print(f"Loaded {len(df):,} bars from {df['timestamp'].min()} to {df['timestamp'].max()}")
    
    print("\nDetecting top patterns...")
    patterns = detect_top_patterns(df)
    
    for name, data in patterns.items():
        count = data['mask'].sum()
        print(f"  {name}: {count:,} signals")
    
    print("\n" + "="*80)
    print("SIMULATION RESULTS")
    print("="*80)
    
    for firm_key, firm_rules in PROP_FIRMS.items():
        print(f"\n{'='*60}")
        print(f"  {firm_rules['name']}")
        print(f"{'='*60}")
        print(f"  Account Size: ${firm_rules['account_size']:,}")
        print(f"  Daily Loss Limit: ${firm_rules['daily_loss_limit']:,}")
        print(f"  Max Drawdown: ${firm_rules['max_drawdown']:,}")
        print(f"  Profit Target: ${firm_rules['profit_target']:,}")
        print(f"  Min Trading Days: {firm_rules['min_trading_days']}")
        
        # Simulate with 1 contract
        sim = PropFirmSimulator(df, firm_rules, patterns, contracts=1)
        result = sim.run_simulation()
        
        print(f"\n  --- RESULTS (1 Contract) ---")
        print(f"  Total Trades: {result['total_trades']}")
        print(f"  Wins: {result['wins']} ({result['wins']/result['total_trades']*100:.1f}%)" if result['total_trades'] > 0 else "  Wins: 0")
        print(f"  Trading Days: {result['trading_days']}")
        print(f"  Final P&L: ${result['final_pnl']:,.2f}")
        print(f"  Max Drawdown: ${result['max_drawdown']:,.2f}")
        print(f"  Peak Balance: ${result['peak_balance']:,.2f}")
        
        status = "[PASSED]" if result['passed'] else "[FAILED]"
        print(f"\n  {status} {result['result_message']}")
        
        # Show best/worst days
        if result['daily_results']:
            best_day = max(result['daily_results'], key=lambda x: x['pnl'])
            worst_day = min(result['daily_results'], key=lambda x: x['pnl'])
            print(f"\n  Best Day: {best_day['date']} -> ${best_day['pnl']:,.2f}")
            print(f"  Worst Day: {worst_day['date']} -> ${worst_day['pnl']:,.2f}")
        
        # Show sample trades
        if result['trades']:
            print(f"\n  Sample Trades (first 5):")
            print(f"  {'Time':<18} {'Pattern':<22} {'Dir':<6} {'P&L':<12} {'Balance':<12}")
            for t in result['trades'][:5]:
                time_str = t['entry_time'].strftime('%Y-%m-%d %H:%M')
                print(f"  {time_str:<18} {t['pattern'][:20]:<22} {t['direction']:<6} "
                      f"${t['pnl_dollars']:>8,.2f}  ${t['balance']:>10,.2f}")
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print("""
    Key Observations:
    - The top candlestick patterns generate many signals but with marginal edge
    - 2:1 RR with 33-38% win rate produces slow, steady gains
    - Most prop firm challenges would take significant time to pass
    - Risk management (position sizing) is critical
    
    Recommendations:
    - Use patterns as FILTERS, not primary entry signals
    - Combine with other confluence factors (S/R, volume, session)
    - Consider higher timeframes for better signal quality
    - Start with smallest position size to preserve capital
    """)

if __name__ == "__main__":
    main()
