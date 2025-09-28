# Cryptocurrency Correlation Analysis Tool

This tool analyzes the correlation between different cryptocurrency tokens by fetching price data from CoinGecko API and performing statistical correlation analysis.

## Setup

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd strawberry-tools
   ```

2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up your configuration:**
   ```bash
   # Copy the example config file
   cp config.example.json config.json
   
   # Edit config.json and add your CoinGecko API key
   # Get a free API key from: https://www.coingecko.com/en/api
   ```

4. **Configure your tokens and API key in `config.json`:**
   - Add your CoinGecko API key (optional, but recommended for higher rate limits)
   - Modify the list of tokens you want to analyze
   - Adjust the analysis period (days) as needed

## Usage

Run the analysis with flexible time periods:

```bash
# 1-year analysis (default)
python3 crypto_correlation_analyzer.py

# 3-month analysis
python3 crypto_correlation_analyzer.py --days 90

# 30-day analysis
python3 crypto_correlation_analyzer.py --days 30

# 2-year analysis
python3 crypto_correlation_analyzer.py --days 730

# Get help and see all options
python3 crypto_correlation_analyzer.py --help
```

The program will:
1. Fetch historical price data for all configured tokens
2. Calculate correlation coefficients between token price movements
3. Display results in a formatted table
4. Save detailed results to `correlation_results.json`

## Configuration

Edit `config.json` to customize your analysis:

```json
{
    "coingecko_api_key": "your_api_key_here",
    "tokens": [
        "bitcoin",
        "ethereum", 
        "cardano",
        "polkadot",
        "chainlink"
    ],
    "days": 30,
    "vs_currency": "usd"
}
```

### Token IDs

Use CoinGecko token IDs (not ticker symbols). Common examples:
- Bitcoin: "bitcoin"
- Ethereum: "ethereum" 
- Cardano: "cardano"
- Polkadot: "polkadot"
- Chainlink: "chainlink"
- Solana: "solana"
- Avalanche: "avalanche-2"

## Output

### Terminal Output
The program displays a correlation matrix table showing how each token correlates with every other token.

### JSON Output
Results are saved to `correlation_results.json` with:
- Timestamp of analysis
- Analysis parameters
- Complete correlation matrix
- Token metadata

## Interpretation

Correlation values range from -1.0 to 1.0:
- **1.0**: Perfect positive correlation (tokens move together)
- **0.0**: No correlation (independent movement)  
- **-1.0**: Perfect negative correlation (tokens move opposite)

Values above 0.7 indicate strong positive correlation.
Values below -0.7 indicate strong negative correlation.