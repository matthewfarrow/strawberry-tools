#!/usr/bin/env python3
"""
Cryptocurrency Correlation Analysis Tool

This program fetches cryptocurrency price data from CoinGecko API,
performs correlation analysis between different tokens, and outputs
the results both as a formatted table and JSON file.
"""

import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from tabulate import tabulate
import time
import os
import argparse
import csv
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional


class CryptoCorrelationAnalyzer:
    """Main class for cryptocurrency correlation analysis"""
    
    def __init__(self, config_file: str = "config.json", days_override: Optional[int] = None):
        """Initialize with configuration file and optional days override"""
        self.config = self.load_config(config_file)
        self.base_url = "https://api.coingecko.com/api/v3"
        self.cache_dir = Path("cache")
        self.cache_dir.mkdir(exist_ok=True)
        
        # Override days parameter if provided
        if days_override is not None:
            self.config['days'] = days_override
        
    def load_config(self, config_file: str) -> dict:
        """Load configuration from JSON file"""
        try:
            with open(config_file, 'r') as f:
                config = json.load(f)
            
            if not config.get('coingecko_api_key'):
                print("Warning: No CoinGecko API key found in config.json")
                print("You can still use the free tier with rate limits")
            
            return config
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file {config_file} not found")
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON in {config_file}")
    
    def _get_cache_key(self, token_id: str, days: int) -> str:
        """Generate cache key for token data"""
        return f"{token_id}_{days}d_{self.config.get('vs_currency', 'usd')}"
    
    def _get_cache_file_path(self, cache_key: str) -> Path:
        """Get cache file path for a given cache key"""
        return self.cache_dir / f"{cache_key}.pkl"
    
    def _is_cache_valid(self, cache_file: Path, max_age_hours: int = 1) -> bool:
        """Check if cache file is valid and not too old"""
        if not cache_file.exists():
            return False
        
        file_age = datetime.now() - datetime.fromtimestamp(cache_file.stat().st_mtime)
        return file_age < timedelta(hours=max_age_hours)
    
    def _save_to_cache(self, cache_key: str, data: pd.DataFrame):
        """Save data to cache"""
        cache_file = self._get_cache_file_path(cache_key)
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump({
                    'data': data,
                    'timestamp': datetime.now(),
                    'cache_key': cache_key
                }, f)
        except Exception as e:
            print(f"Warning: Failed to save cache for {cache_key}: {e}")
    
    def _load_from_cache(self, cache_key: str) -> Optional[pd.DataFrame]:
        """Load data from cache"""
        cache_file = self._get_cache_file_path(cache_key)
        try:
            with open(cache_file, 'rb') as f:
                cached_data = pickle.load(f)
                return cached_data['data']
        except Exception as e:
            print(f"Warning: Failed to load cache for {cache_key}: {e}")
            return None
    
    def fetch_price_data(self, token_id: str, days: int = 30) -> Optional[pd.DataFrame]:
        """
        Fetch historical price data for a single token from CoinGecko with caching
        
        Args:
            token_id: CoinGecko token ID (e.g., 'bitcoin', 'ethereum')
            days: Number of days of historical data to fetch
            
        Returns:
            DataFrame with timestamps and prices, or None if failed
        """
        cache_key = self._get_cache_key(token_id, days)
        cache_file = self._get_cache_file_path(cache_key)
        
        # Try to load from cache first
        if self._is_cache_valid(cache_file, max_age_hours=2):  # Cache valid for 2 hours
            print(f"Loading cached data for {token_id}...")
            cached_data = self._load_from_cache(cache_key)
            if cached_data is not None:
                return cached_data
        
        # Cache miss or invalid, fetch from API
        url = f"{self.base_url}/coins/{token_id}/market_chart"
        
        params = {
            'vs_currency': self.config.get('vs_currency', 'usd'),
            'days': days,
            'interval': 'daily'
        }
        
        # Add API key if available
        if self.config.get('coingecko_api_key'):
            params['x_cg_demo_api_key'] = self.config['coingecko_api_key']
        
        try:
            print(f"Fetching fresh data for {token_id}...")
            response = requests.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            
            if 'prices' not in data:
                print(f"No price data found for {token_id}")
                return None
            
            # Convert to DataFrame
            prices = data['prices']
            df = pd.DataFrame(prices, columns=['timestamp', 'price'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df['date'] = df['timestamp'].dt.date
            df = df.set_index('date')
            
            # Add token column for identification
            df['token'] = token_id
            
            result_df = df[['price', 'token']]
            
            # Save to cache
            self._save_to_cache(cache_key, result_df)
            
            return result_df
            
        except requests.exceptions.RequestException as e:
            print(f"Error fetching data for {token_id}: {e}")
            return None
        except KeyError as e:
            print(f"Unexpected data format for {token_id}: {e}")
            return None
    
    def fetch_all_token_data(self) -> pd.DataFrame:
        """
        Fetch price data for all tokens in config
        
        Returns:
            Combined DataFrame with all token prices
        """
        all_data = []
        tokens = self.config.get('tokens', [])
        days = self.config.get('days', 30)
        
        if not tokens:
            raise ValueError("No tokens specified in config.json")
        
        for token in tokens:
            # Add delay to respect rate limits
            if len(all_data) > 0:
                time.sleep(1)
            
            token_data = self.fetch_price_data(token, days)
            if token_data is not None:
                all_data.append(token_data)
        
        if not all_data:
            raise ValueError("No data could be fetched for any tokens")
        
        # Combine all data
        combined_df = pd.concat(all_data, ignore_index=False)
        return combined_df
    
    def calculate_correlations(self, price_data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        """
        Calculate correlation matrix and returns analysis between all tokens
        
        Args:
            price_data: DataFrame with price data for all tokens
            
        Returns:
            Tuple of (correlation_matrix, returns_summary, data_periods)
        """
        # Pivot data to have tokens as columns
        pivot_df = price_data.pivot_table(
            index=price_data.index, 
            columns='token', 
            values='price'
        )
        
        # Calculate daily returns (percentage change)
        returns = pivot_df.pct_change().dropna()
        
        # Calculate correlation matrix
        correlation_matrix = returns.corr()
        
        # Calculate total returns for the period
        total_returns = (pivot_df.iloc[-1] / pivot_df.iloc[0] - 1)
        
        # Calculate proper annualized returns
        # For periods less than a year, we annualize using compound growth formula: (1 + total_return)^(365/days) - 1
        days_in_analysis = len(pivot_df)
        annualized_returns = {}
        
        for token in total_returns.index:
            total_ret = total_returns[token]
            if days_in_analysis >= 365:
                # For periods >= 1 year, use simple annualization
                annualized_ret = total_ret * (365 / days_in_analysis)
            else:
                # For periods < 1 year, use compound annualization
                if total_ret > -1:  # Avoid negative base for fractional exponent
                    annualized_ret = ((1 + total_ret) ** (365 / days_in_analysis)) - 1
                else:
                    # For extreme losses (>100%), cap the annualized loss
                    annualized_ret = -0.99  # -99% max
            annualized_returns[token] = annualized_ret
        
        annualized_returns_series = pd.Series(annualized_returns)
        
        # Calculate returns summary statistics
        returns_summary = pd.DataFrame({
            'avg_daily_return': returns.mean(),
            'annualized_return': annualized_returns_series,
            'volatility': returns.std(),
            'annualized_volatility': returns.std() * np.sqrt(365),
            'total_return': total_returns,
            'data_points': returns.count()
        }).round(4)
        
        # Track data periods for each token
        data_periods = {}
        for token in pivot_df.columns:
            token_data = pivot_df[token].dropna()
            if len(token_data) > 0:
                data_periods[token] = {
                    'start_date': token_data.index[0].strftime('%Y-%m-%d'),
                    'end_date': token_data.index[-1].strftime('%Y-%m-%d'),
                    'days': len(token_data),
                    'has_full_period': len(token_data) >= (self.config.get('days', 365) * 0.9)  # 90% of requested period
                }
        
        return correlation_matrix, returns_summary, data_periods
    
    def format_correlation_table(self, correlation_matrix: pd.DataFrame, returns_summary: pd.DataFrame, data_periods: dict) -> str:
        """
        Format correlation matrix with opportunity cost ratios
        
        Args:
            correlation_matrix: Correlation matrix DataFrame
            returns_summary: Returns statistics DataFrame
            data_periods: Dictionary with data period info for each token
            
        Returns:
            Formatted table string with correlation and opportunity cost
        """
        # Round to 3 decimal places for readability
        rounded_matrix = correlation_matrix.round(3)
        
        # Create table with headers
        table_data = []
        tokens = list(correlation_matrix.columns)
        
        # Add header row - just token names as columns
        headers = ['Token', 'Ann. Return'] + tokens
        
        # Add data rows
        for row_token in tokens:
            # Get returns data for row token
            row_return = returns_summary.loc[row_token, 'annualized_return']
            ann_return_display = f"{row_return:.1%}"
            
            # Mark limited data tokens with asterisk
            token_display = row_token
            if not data_periods[row_token]['has_full_period']:
                token_display = f"{row_token}*"
                ann_return_display = f"{ann_return_display}*"
            
            # Build row starting with token name and return
            row = [token_display, ann_return_display]
            
            # Add correlation and opportunity cost for each column token
            for col_token in tokens:
                if row_token == col_token:
                    # Self-comparison: show 1.0 correlation and 1.0x opportunity cost
                    row.append("1.0 | 1.0x")
                else:
                    # Calculate correlation
                    corr_val = rounded_matrix.loc[row_token, col_token]
                    
                    # Calculate opportunity cost ratio (row_token_return / col_token_return)
                    col_return = returns_summary.loc[col_token, 'annualized_return']
                    
                    # Handle division by zero or negative returns carefully
                    if col_return == 0:
                        opp_cost = "∞" if row_return > 0 else "0.0x"
                    elif col_return < 0 and row_return >= 0:
                        opp_cost = f"∞"  # Positive return vs negative return
                    elif col_return > 0 and row_return < 0:
                        opp_cost = f"0.0x"  # Negative return vs positive return
                    else:
                        ratio = (1 + row_return) / (1 + col_return)
                        opp_cost = f"{ratio:.1f}x"
                    
                    # Combine correlation and opportunity cost
                    cell_value = f"{corr_val:.3f} | {opp_cost}"
                    
                    # Mark if either token has limited data
                    if not data_periods[row_token]['has_full_period'] or not data_periods[col_token]['has_full_period']:
                        cell_value = f"{cell_value}*"
                    
                    row.append(cell_value)
            
            table_data.append(row)
        
        # Add explanatory note
        table_output = tabulate(table_data, headers=headers, tablefmt='grid')
        table_output += "\n\nCell Format: [Correlation] | [Opportunity Cost Ratio]"
        table_output += "\nOpportunity Cost: How much you gain/lose by holding row token vs column token"
        table_output += "\nExample: BTC vs AKT cell shows BTC correlation to AKT | BTC_performance/AKT_performance"
        
        return table_output
    
    def save_correlation_json(self, correlation_matrix: pd.DataFrame, output_file: str = "correlation_results.json"):
        """
        Save correlation results to JSON file
        
        Args:
            correlation_matrix: Correlation matrix DataFrame
            output_file: Output JSON file path
        """
        # Convert to dictionary format
        correlation_dict = {}
        tokens = list(correlation_matrix.columns)
        
        for token1 in tokens:
            correlation_dict[token1] = {}
            for token2 in tokens:
                correlation_dict[token1][token2] = round(correlation_matrix.loc[token1, token2], 4)
        
        # Add metadata
        results = {
            "timestamp": datetime.now().isoformat(),
            "analysis_period_days": self.config.get('days', 30),
            "vs_currency": self.config.get('vs_currency', 'usd'),
            "tokens_analyzed": tokens,
            "correlation_matrix": correlation_dict
        }
        
        # Save to file (overwrite existing)
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Correlation results saved to {output_file}")
    
    def save_correlation_csv(self, correlation_matrix: pd.DataFrame, output_file: str = "correlation_results.csv"):
        """
        Save correlation results to CSV file
        
        Args:
            correlation_matrix: Correlation matrix DataFrame
            output_file: Output CSV file path
        """
        # Round to 4 decimal places for readability
        rounded_matrix = correlation_matrix.round(4)
        
        # Save the correlation matrix directly as CSV
        # This preserves the matrix format with token names as both row and column headers
        rounded_matrix.to_csv(output_file)
        
        print(f"Correlation matrix saved to {output_file}")
    
    def clear_cache(self):
        """Clear all cached data"""
        try:
            import shutil
            if self.cache_dir.exists():
                shutil.rmtree(self.cache_dir)
                self.cache_dir.mkdir(exist_ok=True)
                print("Cache cleared successfully")
            else:
                print("No cache directory found")
        except Exception as e:
            print(f"Error clearing cache: {e}")
    
    def cache_info(self):
        """Display cache information"""
        if not self.cache_dir.exists():
            print("No cache directory found")
            return
        
        cache_files = list(self.cache_dir.glob("*.pkl"))
        if not cache_files:
            print("No cached files found")
            return
        
        print(f"Cache directory: {self.cache_dir}")
        print(f"Number of cached files: {len(cache_files)}")
        
        total_size = sum(f.stat().st_size for f in cache_files)
        print(f"Total cache size: {total_size / 1024:.1f} KB")
        
        print("\nCached tokens:")
        for cache_file in sorted(cache_files):
            try:
                with open(cache_file, 'rb') as f:
                    cached_data = pickle.load(f)
                    timestamp = cached_data['timestamp']
                    age = datetime.now() - timestamp
                    cache_key = cached_data['cache_key']
                    print(f"  {cache_key}: {timestamp.strftime('%Y-%m-%d %H:%M')} ({age.total_seconds()/3600:.1f}h ago)")
            except Exception:
                print(f"  {cache_file.name}: (corrupted)")
    
    def analyze_diversification_opportunities(self, correlation_matrix: pd.DataFrame, returns_summary: pd.DataFrame) -> str:
        """
        Analyze and present key diversification insights
        
        Args:
            correlation_matrix: Correlation matrix DataFrame
            returns_summary: Returns statistics DataFrame
            
        Returns:
            Formatted analysis string
        """
        analysis = []
        analysis.append("\nKEY DIVERSIFICATION INSIGHTS")
        analysis.append("=" * 50)
        
        # Find best performers
        best_performers = returns_summary['annualized_return'].sort_values(ascending=False).head(3)
        analysis.append("\n🚀 TOP PERFORMERS:")
        for token, return_val in best_performers.items():
            analysis.append(f"   {token}: {return_val:.1%}")
        
        # Find lowest correlations (best diversification pairs)
        correlations_flat = []
        tokens = correlation_matrix.columns.tolist()
        
        for i, token1 in enumerate(tokens):
            for j, token2 in enumerate(tokens):
                if i < j:  # Avoid duplicates and self-correlations
                    corr_val = correlation_matrix.loc[token1, token2]
                    correlations_flat.append((abs(corr_val), corr_val, token1, token2))
        
        # Sort by absolute correlation (lowest first = best diversification)
        correlations_flat.sort(key=lambda x: x[0])
        
        analysis.append("\n📊 BEST DIVERSIFICATION PAIRS (lowest correlation):")
        for i, (abs_corr, corr, token1, token2) in enumerate(correlations_flat[:3]):
            analysis.append(f"   {token1} ↔ {token2}: {corr:.3f}")
        
        # Find negative correlations (hedging opportunities)
        negative_corrs = [(corr, token1, token2) for abs_corr, corr, token1, token2 in correlations_flat if corr < 0]
        if negative_corrs:
            analysis.append("\n🔄 HEDGING OPPORTUNITIES (negative correlation):")
            for corr, token1, token2 in sorted(negative_corrs)[:3]:
                analysis.append(f"   {token1} ↔ {token2}: {corr:.3f}")
        else:
            analysis.append("\n🔄 HEDGING OPPORTUNITIES: None found (all correlations positive)")
        
        return "\n".join(analysis)
    
    def format_limited_data_footnotes(self, data_periods: dict) -> str:
        """
        Format footnotes for tokens with limited data
        
        Args:
            data_periods: Dictionary with data period info for each token
            
        Returns:
            Formatted footnotes string, empty if no limited data tokens
        """
        limited_tokens = []
        for token, period_info in data_periods.items():
            if not period_info['has_full_period']:
                days_available = period_info['days']
                limited_tokens.append(f"{token} ({days_available} days)")
        
        if limited_tokens:
            footnotes = ["\nDATA LIMITATIONS:"]
            footnotes.append("* Tokens marked with asterisk have limited historical data:")
            for token_info in limited_tokens:
                footnotes.append(f"  - {token_info}")
            footnotes.append("  Returns and correlations for these tokens may be less reliable.")
            return "\n".join(footnotes)
        
        return ""
    
    def run_analysis(self):
        """
        Main function to run the complete correlation analysis
        """
        try:
            print("Starting Cryptocurrency Correlation Analysis...")
            print("=" * 50)
            
            # Fetch price data
            print("Fetching price data from CoinGecko...")
            price_data = self.fetch_all_token_data()
            
            print(f"Successfully fetched data for {len(price_data['token'].unique())} tokens")
            print(f"Data range: {price_data.index.min()} to {price_data.index.max()}")
            print()
            
            # Calculate correlations and returns
            print("Calculating correlations and returns analysis...")
            correlation_matrix, returns_summary, data_periods = self.calculate_correlations(price_data)
            
            # Display results in enhanced table format
            print("CORRELATION & RETURNS ANALYSIS")
            print("=" * 80)
            table_output = self.format_correlation_table(correlation_matrix, returns_summary, data_periods)
            print(table_output)
            
            # Show diversification opportunities
            diversification_analysis = self.analyze_diversification_opportunities(correlation_matrix, returns_summary)
            print(diversification_analysis)
            
            # Show limited data footnotes if any
            footnotes = self.format_limited_data_footnotes(data_periods)
            if footnotes:
                print(footnotes)
            
            print()
            
            # Save to JSON and CSV
            self.save_correlation_json(correlation_matrix)
            self.save_correlation_csv(correlation_matrix)
            
            print("Analysis complete!")
            print("\nInterpretation:")
            print("- Values close to 1.0: Strong positive correlation")
            print("- Values close to 0.0: No correlation")
            print("- Values close to -1.0: Strong negative correlation")
            
        except Exception as e:
            print(f"Error during analysis: {e}")
            raise


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Cryptocurrency Correlation Analysis Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                    # Use default 365 days (1 year)
  %(prog)s --days 30          # Analyze past 30 days
  %(prog)s --days 90          # Analyze past 90 days (3 months)
  %(prog)s --days 180         # Analyze past 180 days (6 months)
  %(prog)s --days 730         # Analyze past 730 days (2 years)
  %(prog)s --clear-cache      # Clear all cached data
  %(prog)s --cache-info       # Show cache information

Caching:
  Data is automatically cached for 2 hours to reduce API calls.
  Use --clear-cache to force fresh data retrieval.

Interpretation of correlation values:
  1.0  = Perfect positive correlation (move together)
  0.7+ = Strong positive correlation
  0.3+ = Moderate positive correlation
  0.0  = No correlation (independent movement)
 -0.3- = Moderate negative correlation
 -0.7- = Strong negative correlation
 -1.0  = Perfect negative correlation (move opposite)
        """
    )
    
    parser.add_argument(
        '--days', 
        type=int, 
        default=365,
        help='Number of days of historical data to analyze (default: 365 days / 1 year)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.json',
        help='Path to configuration file (default: config.json)'
    )
    
    parser.add_argument(
        '--clear-cache',
        action='store_true',
        help='Clear all cached data and exit'
    )
    
    parser.add_argument(
        '--cache-info',
        action='store_true',
        help='Show cache information and exit'
    )
    
    args = parser.parse_args()
    
    try:
        analyzer = CryptoCorrelationAnalyzer(
            config_file=args.config,
            days_override=args.days
        )
        
        # Handle cache management commands
        if args.clear_cache:
            analyzer.clear_cache()
            return 0
        
        if args.cache_info:
            analyzer.cache_info()
            return 0
        
        print(f"Analyzing correlation over the past {args.days} days ({args.days/365:.1f} years)")
        print("=" * 60)
        
        analyzer.run_analysis()
    except Exception as e:
        print(f"Fatal error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())