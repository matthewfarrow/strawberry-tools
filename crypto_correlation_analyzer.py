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
from typing import Dict, List, Tuple, Optional


class CryptoCorrelationAnalyzer:
    """Main class for cryptocurrency correlation analysis"""
    
    def __init__(self, config_file: str = "config.json", days_override: Optional[int] = None):
        """Initialize with configuration file and optional days override"""
        self.config = self.load_config(config_file)
        self.base_url = "https://api.coingecko.com/api/v3"
        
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
    
    def fetch_price_data(self, token_id: str, days: int = 30) -> Optional[pd.DataFrame]:
        """
        Fetch historical price data for a single token from CoinGecko
        
        Args:
            token_id: CoinGecko token ID (e.g., 'bitcoin', 'ethereum')
            days: Number of days of historical data to fetch
            
        Returns:
            DataFrame with timestamps and prices, or None if failed
        """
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
            print(f"Fetching data for {token_id}...")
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
            
            return df[['price', 'token']]
            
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
    
    def calculate_correlations(self, price_data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate correlation matrix between all tokens
        
        Args:
            price_data: DataFrame with price data for all tokens
            
        Returns:
            Correlation matrix as DataFrame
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
        
        return correlation_matrix
    
    def format_correlation_table(self, correlation_matrix: pd.DataFrame) -> str:
        """
        Format correlation matrix as a readable table
        
        Args:
            correlation_matrix: Correlation matrix DataFrame
            
        Returns:
            Formatted table string
        """
        # Round to 3 decimal places for readability
        rounded_matrix = correlation_matrix.round(3)
        
        # Create table with headers
        table_data = []
        tokens = list(correlation_matrix.columns)
        
        # Add header row
        headers = ['Token'] + tokens
        
        # Add data rows
        for token in tokens:
            row = [token] + [rounded_matrix.loc[token, col] for col in tokens]
            table_data.append(row)
        
        return tabulate(table_data, headers=headers, tablefmt='grid')
    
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
            
            # Calculate correlations
            print("Calculating correlations...")
            correlation_matrix = self.calculate_correlations(price_data)
            
            # Display results in table format
            print("CORRELATION ANALYSIS RESULTS")
            print("=" * 50)
            table_output = self.format_correlation_table(correlation_matrix)
            print(table_output)
            print()
            
            # Save to JSON
            self.save_correlation_json(correlation_matrix)
            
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
    
    args = parser.parse_args()
    
    try:
        print(f"Analyzing correlation over the past {args.days} days ({args.days/365:.1f} years)")
        print("=" * 60)
        
        analyzer = CryptoCorrelationAnalyzer(
            config_file=args.config,
            days_override=args.days
        )
        analyzer.run_analysis()
    except Exception as e:
        print(f"Fatal error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())