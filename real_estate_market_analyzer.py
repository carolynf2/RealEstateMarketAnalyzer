import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from typing import Dict, List, Tuple, Union, Optional, Any
import warnings
from datetime import datetime, timedelta

class RealEstateMarketAnalyzer:
    """
    Real Estate Market Analyzer for Public Housing Data implementing:
    - Price Trend Analysis (growth rates, seasonality, cycles)
    - Housing Affordability Metrics (price-to-income ratios, affordability indices)
    - Market Efficiency Analysis (price volatility, momentum indicators)
    - Demographic Analysis (population correlations, age distributions)
    - Geographic Analysis (spatial clustering, regional comparisons)
    - Rental Market Analysis (yield calculations, rental vs purchase decisions)
    - Investment Metrics (ROI, cash flow, cap rates)
    """
    
    def __init__(self, housing_data: pd.DataFrame, 
                 date_column: str = 'date',
                 price_column: str = 'median_price',
                 location_column: str = 'location'):
        """
        Initialize real estate market analyzer
        
        Args:
            housing_data: DataFrame with housing market data
            date_column: Name of date column
            price_column: Name of price column
            location_column: Name of location/region column
        """
        self.data = housing_data.copy()
        self.date_column = date_column
        self.price_column = price_column
        self.location_column = location_column
        
        # Ensure date column is datetime
        if self.date_column in self.data.columns:
            self.data[self.date_column] = pd.to_datetime(self.data[self.date_column])
            self.data = self.data.sort_values(self.date_column)
        
        # Validate required columns
        required_columns = [date_column, price_column]
        missing_columns = [col for col in required_columns if col not in self.data.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        self.locations = self.data[location_column].unique() if location_column in self.data.columns else ['All']
        self.date_range = (self.data[date_column].min(), self.data[date_column].max()) if date_column in self.data.columns else None
        
    def price_trend_analysis(self, location: Optional[str] = None, 
                           period: str = 'monthly') -> Dict:
        """
        Analyze price trends and growth patterns
        
        Args:
            location: Specific location to analyze (None for all)
            period: Aggregation period ('daily', 'weekly', 'monthly', 'quarterly', 'yearly')
            
        Returns:
            Dictionary with trend analysis results
        """
        # Filter data by location
        if location and self.location_column in self.data.columns:
            data = self.data[self.data[self.location_column] == location].copy()
        else:
            data = self.data.copy()
        
        if len(data) < 3:
            return {'error': 'Insufficient data for trend analysis'}
        
        # Aggregate by period
        data = data.set_index(self.date_column)
        
        freq_map = {
            'daily': 'D',
            'weekly': 'W',
            'monthly': 'M',
            'quarterly': 'Q',
            'yearly': 'Y'
        }
        
        freq = freq_map.get(period, 'M')
        aggregated = data.resample(freq)[self.price_column].mean().dropna()
        
        if len(aggregated) < 3:
            return {'error': 'Insufficient data after aggregation'}
        
        # Calculate returns and growth metrics
        price_changes = aggregated.pct_change().dropna()
        log_returns = np.log(aggregated / aggregated.shift(1)).dropna()
        
        # Trend statistics
        total_return = (aggregated.iloc[-1] / aggregated.iloc[0] - 1) * 100
        annualized_return = ((aggregated.iloc[-1] / aggregated.iloc[0]) ** (12/len(aggregated)) - 1) * 100
        volatility = price_changes.std() * np.sqrt(12) * 100  # Annualized volatility
        
        # Linear trend
        x = np.arange(len(aggregated))
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, aggregated.values)
        
        # Seasonality analysis (if sufficient data)
        seasonality = {}
        if len(aggregated) >= 24 and period in ['monthly', 'quarterly']:
            monthly_data = data.resample('M')[self.price_column].mean().dropna()
            if len(monthly_data) >= 24:
                seasonal_pattern = monthly_data.groupby(monthly_data.index.month).mean()
                seasonality = {
                    'seasonal_pattern': seasonal_pattern,
                    'seasonal_strength': seasonal_pattern.std() / seasonal_pattern.mean(),
                    'peak_month': seasonal_pattern.idxmax(),
                    'trough_month': seasonal_pattern.idxmin()
                }
        
        # Price momentum indicators
        if len(aggregated) >= 6:
            ma_3 = aggregated.rolling(3).mean()
            ma_6 = aggregated.rolling(6).mean()
            momentum = {
                'current_vs_3m_ma': ((aggregated.iloc[-1] / ma_3.iloc[-1]) - 1) * 100,
                'current_vs_6m_ma': ((aggregated.iloc[-1] / ma_6.iloc[-1]) - 1) * 100,
                'price_momentum': 'bullish' if aggregated.iloc[-1] > ma_3.iloc[-1] > ma_6.iloc[-1] else 'bearish'
            }
        else:
            momentum = {}
        
        return {
            'location': location or 'All',
            'period': period,
            'price_series': aggregated,
            'total_return_pct': total_return,
            'annualized_return_pct': annualized_return,
            'volatility_pct': volatility,
            'trend_slope': slope,
            'trend_r_squared': r_value ** 2,
            'trend_p_value': p_value,
            'price_changes': price_changes,
            'log_returns': log_returns,
            'seasonality': seasonality,
            'momentum': momentum,
            'current_price': aggregated.iloc[-1],
            'price_range': (aggregated.min(), aggregated.max()),
            'data_points': len(aggregated)
        }
    
    def housing_affordability_analysis(self, income_data: Optional[pd.DataFrame] = None,
                                     mortgage_rate: float = 0.07,
                                     down_payment_pct: float = 0.20) -> Dict:
        """
        Analyze housing affordability metrics
        
        Args:
            income_data: DataFrame with income data by location/date
            mortgage_rate: Annual mortgage interest rate
            down_payment_pct: Down payment percentage
            
        Returns:
            Dictionary with affordability analysis
        """
        affordability_metrics = {}
        
        # Group by location if available
        if self.location_column in self.data.columns:
            locations = self.data[self.location_column].unique()
        else:
            locations = ['All']
        
        for location in locations:
            if location != 'All':
                location_data = self.data[self.data[self.location_column] == location]
            else:
                location_data = self.data
            
            if len(location_data) == 0:
                continue
            
            # Get recent price data
            recent_price = location_data[self.price_column].iloc[-1]
            
            # Calculate affordability metrics
            metrics = {}
            
            # Basic affordability calculations
            loan_amount = recent_price * (1 - down_payment_pct)
            down_payment = recent_price * down_payment_pct
            
            # Monthly mortgage payment (P&I only)
            monthly_rate = mortgage_rate / 12
            n_payments = 30 * 12  # 30-year mortgage
            
            if monthly_rate > 0:
                monthly_payment = loan_amount * (monthly_rate * (1 + monthly_rate)**n_payments) / \
                                ((1 + monthly_rate)**n_payments - 1)
            else:
                monthly_payment = loan_amount / n_payments
            
            metrics['median_price'] = recent_price
            metrics['down_payment_required'] = down_payment
            metrics['loan_amount'] = loan_amount
            metrics['monthly_payment'] = monthly_payment
            metrics['annual_payment'] = monthly_payment * 12
            
            # If income data provided, calculate ratios
            if income_data is not None and 'median_income' in income_data.columns:
                if self.location_column in income_data.columns:
                    income_location_data = income_data[income_data[self.location_column] == location]
                else:
                    income_location_data = income_data
                
                if len(income_location_data) > 0:
                    median_income = income_location_data['median_income'].iloc[-1]
                    
                    # Standard affordability ratios
                    price_to_income_ratio = recent_price / median_income
                    payment_to_income_ratio = (monthly_payment * 12) / median_income
                    
                    # Affordability index (100 = perfectly affordable at 30% of income)
                    affordable_payment = median_income * 0.30  # 30% of income
                    affordability_index = (affordable_payment / (monthly_payment * 12)) * 100
                    
                    metrics.update({
                        'median_income': median_income,
                        'price_to_income_ratio': price_to_income_ratio,
                        'payment_to_income_ratio': payment_to_income_ratio,
                        'affordability_index': affordability_index,
                        'required_income_for_30pct': (monthly_payment * 12) / 0.30,
                        'affordable_price_at_income': median_income * 3.5  # Rule of thumb
                    })
            
            affordability_metrics[location] = metrics
        
        return {
            'affordability_by_location': affordability_metrics,
            'assumptions': {
                'mortgage_rate': mortgage_rate,
                'down_payment_pct': down_payment_pct,
                'loan_term_years': 30
            }
        }
    
    def market_efficiency_analysis(self, window: int = 12) -> Dict:
        """
        Analyze market efficiency and price dynamics
        
        Args:
            window: Rolling window for calculations
            
        Returns:
            Dictionary with efficiency metrics
        """
        efficiency_metrics = {}
        
        for location in self.locations:
            if location != 'All' and self.location_column in self.data.columns:
                location_data = self.data[self.data[self.location_column] == location]
            else:
                location_data = self.data
            
            if len(location_data) < window + 5:
                continue
            
            # Calculate price series
            location_data = location_data.set_index(self.date_column)
            prices = location_data[self.price_column].resample('M').mean().dropna()
            
            if len(prices) < window + 3:
                continue
            
            # Price returns
            returns = prices.pct_change().dropna()
            log_returns = np.log(prices / prices.shift(1)).dropna()
            
            # Market efficiency tests
            metrics = {}
            
            # 1. Autocorrelation test (efficient markets should have low autocorrelation)
            if len(returns) > 1:
                autocorr_1 = returns.autocorr(lag=1)
                autocorr_3 = returns.autocorr(lag=3)
                autocorr_6 = returns.autocorr(lag=6)
                
                metrics['autocorrelation'] = {
                    'lag_1': autocorr_1,
                    'lag_3': autocorr_3,
                    'lag_6': autocorr_6,
                    'efficiency_score': 1 - abs(autocorr_1)  # Higher = more efficient
                }
            
            # 2. Variance ratio test
            if len(log_returns) >= 24:
                vr_2 = self._variance_ratio(log_returns, 2)
                vr_4 = self._variance_ratio(log_returns, 4)
                
                metrics['variance_ratio'] = {
                    'vr_2_period': vr_2,
                    'vr_4_period': vr_4,
                    'random_walk_likelihood': 1 - abs(vr_2 - 1)  # Should be close to 1 for random walk
                }
            
            # 3. Price momentum and mean reversion
            rolling_returns = returns.rolling(window).mean()
            price_momentum = returns.rolling(3).mean().iloc[-1]
            
            # Mean reversion test (correlation between past returns and future returns)
            if len(returns) >= window * 2:
                past_returns = returns.rolling(window).mean().shift(1).dropna()
                future_returns = returns.rolling(window).mean().dropna()
                
                # Align series
                common_index = past_returns.index.intersection(future_returns.index)
                if len(common_index) > 10:
                    mean_reversion_corr = past_returns.loc[common_index].corr(future_returns.loc[common_index])
                    metrics['mean_reversion'] = {
                        'correlation': mean_reversion_corr,
                        'tendency': 'mean_reverting' if mean_reversion_corr < -0.1 else 'momentum' if mean_reversion_corr > 0.1 else 'neutral'
                    }
            
            # 4. Price volatility clustering (GARCH effects)
            squared_returns = returns ** 2
            vol_clustering = squared_returns.autocorr(lag=1)
            
            metrics['volatility_clustering'] = {
                'garch_effect': vol_clustering,
                'volatility_persistence': 'high' if vol_clustering > 0.3 else 'moderate' if vol_clustering > 0.1 else 'low'
            }
            
            # 5. Market timing indicators
            rolling_vol = returns.rolling(window).std()
            current_vol = rolling_vol.iloc[-1]
            avg_vol = rolling_vol.mean()
            
            metrics['market_timing'] = {
                'current_volatility': current_vol,
                'average_volatility': avg_vol,
                'volatility_regime': 'high' if current_vol > avg_vol * 1.5 else 'low' if current_vol < avg_vol * 0.7 else 'normal',
                'momentum_3m': price_momentum
            }
            
            # Overall efficiency score
            efficiency_components = []
            if 'autocorrelation' in metrics:
                efficiency_components.append(metrics['autocorrelation']['efficiency_score'])
            if 'variance_ratio' in metrics:
                efficiency_components.append(metrics['variance_ratio']['random_walk_likelihood'])
            
            if efficiency_components:
                overall_efficiency = np.mean(efficiency_components)
                metrics['overall_efficiency_score'] = overall_efficiency
                metrics['market_classification'] = self._classify_market_efficiency(overall_efficiency)
            
            efficiency_metrics[location] = metrics
        
        return {
            'efficiency_by_location': efficiency_metrics,
            'window_periods': window
        }
    
    def _variance_ratio(self, log_returns: pd.Series, k: int) -> float:
        """Calculate variance ratio test statistic"""
        if len(log_returns) < k * 4:
            return np.nan
        
        # k-period returns
        k_returns = log_returns.rolling(k).sum().dropna()
        
        # Variance ratio
        var_1 = log_returns.var()
        var_k = k_returns.var()
        
        if var_1 > 0:
            return var_k / (k * var_1)
        else:
            return np.nan
    
    def _classify_market_efficiency(self, efficiency_score: float) -> str:
        """Classify market efficiency based on score"""
        if efficiency_score >= 0.8:
            return "Highly Efficient"
        elif efficiency_score >= 0.6:
            return "Moderately Efficient"
        elif efficiency_score >= 0.4:
            return "Weakly Efficient"
        else:
            return "Inefficient"
    
    def demographic_analysis(self, demographic_data: pd.DataFrame) -> Dict:
        """
        Analyze relationship between demographics and housing prices
        
        Args:
            demographic_data: DataFrame with demographic variables
            
        Returns:
            Dictionary with demographic analysis
        """
        if demographic_data is None or len(demographic_data) == 0:
            return {'error': 'No demographic data provided'}
        
        # Merge with housing data
        merge_columns = [col for col in [self.location_column, self.date_column] 
                        if col in demographic_data.columns and col in self.data.columns]
        
        if not merge_columns:
            return {'error': 'No common columns for merging demographic data'}
        
        merged_data = pd.merge(self.data, demographic_data, on=merge_columns, how='inner')
        
        if len(merged_data) == 0:
            return {'error': 'No data after merging'}
        
        # Analyze correlations with price
        numeric_columns = merged_data.select_dtypes(include=[np.number]).columns
        demographic_columns = [col for col in numeric_columns 
                              if col not in [self.price_column, self.date_column]]
        
        correlations = {}
        regression_results = {}
        
        for demo_col in demographic_columns:
            # Skip if too many missing values
            if merged_data[demo_col].isna().sum() / len(merged_data) > 0.3:
                continue
            
            # Correlation with price
            clean_data = merged_data[[self.price_column, demo_col]].dropna()
            if len(clean_data) > 10:
                corr_coef = clean_data[self.price_column].corr(clean_data[demo_col])
                correlations[demo_col] = corr_coef
                
                # Simple regression
                X = clean_data[demo_col].values.reshape(-1, 1)
                y = clean_data[self.price_column].values
                
                reg = LinearRegression().fit(X, y)
                r2 = reg.score(X, y)
                
                regression_results[demo_col] = {
                    'coefficient': reg.coef_[0],
                    'intercept': reg.intercept_,
                    'r_squared': r2,
                    'correlation': corr_coef
                }
        
        # Identify key demographic drivers
        if correlations:
            strongest_positive = max(correlations.items(), key=lambda x: x[1] if x[1] > 0 else -np.inf)
            strongest_negative = min(correlations.items(), key=lambda x: x[1] if x[1] < 0 else np.inf)
            
            return {
                'correlations': correlations,
                'regression_results': regression_results,
                'strongest_positive_driver': strongest_positive,
                'strongest_negative_driver': strongest_negative,
                'merged_data_size': len(merged_data),
                'demographic_variables': demographic_columns
            }
        else:
            return {'error': 'No valid demographic correlations found'}
    
    def geographic_analysis(self, coordinates: Optional[pd.DataFrame] = None) -> Dict:
        """
        Analyze geographic patterns in housing prices
        
        Args:
            coordinates: DataFrame with location coordinates (lat, lon)
            
        Returns:
            Dictionary with geographic analysis
        """
        if self.location_column not in self.data.columns:
            return {'error': 'No location column available for geographic analysis'}
        
        # Calculate summary statistics by location
        location_stats = self.data.groupby(self.location_column)[self.price_column].agg([
            'mean', 'median', 'std', 'min', 'max', 'count'
        ]).round(2)
        
        # Price rankings
        location_stats['price_rank'] = location_stats['median'].rank(ascending=False)
        location_stats['price_percentile'] = location_stats['median'].rank(pct=True) * 100
        
        # Price spread analysis
        location_stats['cv'] = location_stats['std'] / location_stats['mean']  # Coefficient of variation
        location_stats['price_range'] = location_stats['max'] - location_stats['min']
        
        # Regional clustering if coordinates provided
        clustering_results = {}
        if coordinates is not None and 'latitude' in coordinates.columns and 'longitude' in coordinates.columns:
            # Merge coordinates
            coords_merged = pd.merge(location_stats.reset_index(), coordinates, 
                                   left_on=self.location_column, right_on=self.location_column, how='inner')
            
            if len(coords_merged) >= 3:
                # K-means clustering based on price and location
                features = coords_merged[['latitude', 'longitude', 'median']].values
                scaler = StandardScaler()
                features_scaled = scaler.fit_transform(features)
                
                # Determine optimal number of clusters
                max_clusters = min(5, len(coords_merged) // 2)
                if max_clusters >= 2:
                    inertias = []
                    K_range = range(2, max_clusters + 1)
                    
                    for k in K_range:
                        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                        kmeans.fit(features_scaled)
                        inertias.append(kmeans.inertia_)
                    
                    # Use elbow method (simplified)
                    optimal_k = K_range[np.argmax(np.diff(inertias, 2)) + 2] if len(inertias) > 2 else 2
                    
                    # Final clustering
                    final_kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
                    coords_merged['cluster'] = final_kmeans.fit_predict(features_scaled)
                    
                    # Cluster statistics
                    cluster_stats = coords_merged.groupby('cluster').agg({
                        'median': ['mean', 'std', 'count'],
                        'latitude': 'mean',
                        'longitude': 'mean'
                    }).round(3)
                    
                    clustering_results = {
                        'optimal_clusters': optimal_k,
                        'cluster_assignments': coords_merged[['location', 'cluster']].set_index('location')['cluster'].to_dict(),
                        'cluster_stats': cluster_stats,
                        'coordinates_data': coords_merged
                    }
        
        # Price dispersion metrics
        overall_median = self.data[self.price_column].median()
        location_stats['price_premium'] = ((location_stats['median'] / overall_median) - 1) * 100
        
        # Identify outliers
        q75, q25 = location_stats['median'].quantile([0.75, 0.25])
        iqr = q75 - q25
        outlier_threshold_high = q75 + 1.5 * iqr
        outlier_threshold_low = q25 - 1.5 * iqr
        
        high_price_outliers = location_stats[location_stats['median'] > outlier_threshold_high].index.tolist()
        low_price_outliers = location_stats[location_stats['median'] < outlier_threshold_low].index.tolist()
        
        return {
            'location_statistics': location_stats,
            'clustering_results': clustering_results,
            'price_outliers': {
                'high_price_locations': high_price_outliers,
                'low_price_locations': low_price_outliers,
                'threshold_high': outlier_threshold_high,
                'threshold_low': outlier_threshold_low
            },
            'dispersion_metrics': {
                'overall_median': overall_median,
                'price_inequality_gini': self._calculate_gini_coefficient(location_stats['median']),
                'price_range': location_stats['median'].max() - location_stats['median'].min(),
                'coefficient_of_variation': location_stats['median'].std() / location_stats['median'].mean()
            }
        }
    
    def _calculate_gini_coefficient(self, values: pd.Series) -> float:
        """Calculate Gini coefficient for price inequality"""
        sorted_values = np.sort(values.dropna())
        n = len(sorted_values)
        
        if n == 0:
            return np.nan
        
        index = np.arange(1, n + 1)
        return (2 * np.sum(index * sorted_values)) / (n * np.sum(sorted_values)) - (n + 1) / n
    
    def rental_market_analysis(self, rental_data: Optional[pd.DataFrame] = None) -> Dict:
        """
        Analyze rental market and investment metrics
        
        Args:
            rental_data: DataFrame with rental price data
            
        Returns:
            Dictionary with rental analysis
        """
        if rental_data is None:
            # Estimate rental yields using rule of thumb (1% rule)
            estimated_analysis = {}
            
            for location in self.locations:
                if location != 'All' and self.location_column in self.data.columns:
                    location_data = self.data[self.data[self.location_column] == location]
                else:
                    location_data = self.data
                
                if len(location_data) == 0:
                    continue
                
                median_price = location_data[self.price_column].median()
                
                # Estimated monthly rent (1% rule = 12% annual yield)
                estimated_monthly_rent = median_price * 0.01
                estimated_annual_rent = estimated_monthly_rent * 12
                
                estimated_analysis[location] = {
                    'median_price': median_price,
                    'estimated_monthly_rent': estimated_monthly_rent,
                    'estimated_annual_rent': estimated_annual_rent,
                    'estimated_gross_yield': 12.0,  # 1% rule assumption
                    'price_to_rent_ratio': median_price / estimated_monthly_rent
                }
            
            return {
                'rental_analysis': estimated_analysis,
                'note': 'Analysis based on 1% rule estimates (no rental data provided)'
            }
        
        # Actual rental analysis with provided data
        rental_analysis = {}
        
        # Merge rental data with housing data
        merge_columns = [col for col in [self.location_column, self.date_column] 
                        if col in rental_data.columns and col in self.data.columns]
        
        if not merge_columns:
            return {'error': 'No common columns for merging rental data'}
        
        merged_data = pd.merge(self.data, rental_data, on=merge_columns, how='inner', suffixes=('_buy', '_rent'))
        
        if len(merged_data) == 0:
            return {'error': 'No data after merging rental information'}
        
        # Identify rent column
        rent_columns = [col for col in merged_data.columns if 'rent' in col.lower() and col != self.price_column]
        if not rent_columns:
            return {'error': 'No rental price column found in rental data'}
        
        rent_column = rent_columns[0]  # Use first rent column found
        
        # Calculate rental metrics by location
        for location in merged_data[self.location_column].unique():
            location_data = merged_data[merged_data[self.location_column] == location]
            
            if len(location_data) == 0:
                continue
            
            # Get recent data
            recent_data = location_data.iloc[-1]
            purchase_price = recent_data[self.price_column]
            monthly_rent = recent_data[rent_column]
            annual_rent = monthly_rent * 12
            
            # Investment metrics
            gross_yield = (annual_rent / purchase_price) * 100
            price_to_rent_ratio = purchase_price / monthly_rent
            
            # Estimated net yield (assuming 25% expenses)
            net_yield = gross_yield * 0.75
            
            # Cash flow analysis (simplified)
            estimated_expenses = annual_rent * 0.25  # 25% of rent
            net_cash_flow = annual_rent - estimated_expenses
            
            # Mortgage scenarios
            mortgage_scenarios = {}
            for down_payment_pct in [0.20, 0.25, 0.30]:
                loan_amount = purchase_price * (1 - down_payment_pct)
                down_payment = purchase_price * down_payment_pct
                
                # Assume 7% interest rate, 30-year mortgage
                monthly_rate = 0.07 / 12
                n_payments = 30 * 12
                
                if monthly_rate > 0:
                    monthly_mortgage = loan_amount * (monthly_rate * (1 + monthly_rate)**n_payments) / \
                                     ((1 + monthly_rate)**n_payments - 1)
                else:
                    monthly_mortgage = loan_amount / n_payments
                
                annual_mortgage = monthly_mortgage * 12
                cash_flow_after_mortgage = net_cash_flow - annual_mortgage
                cash_on_cash_return = (cash_flow_after_mortgage / down_payment) * 100 if down_payment > 0 else 0
                
                mortgage_scenarios[f'{int(down_payment_pct*100)}%_down'] = {
                    'down_payment': down_payment,
                    'loan_amount': loan_amount,
                    'monthly_mortgage': monthly_mortgage,
                    'annual_mortgage': annual_mortgage,
                    'cash_flow_after_mortgage': cash_flow_after_mortgage,
                    'cash_on_cash_return': cash_on_cash_return
                }
            
            # Buy vs rent decision analysis
            monthly_ownership_cost = (purchase_price * 0.07 / 12) + (purchase_price * 0.012 / 12)  # 7% opportunity cost + 1.2% maintenance/taxes
            buy_vs_rent_ratio = monthly_ownership_cost / monthly_rent
            
            rental_analysis[location] = {
                'purchase_price': purchase_price,
                'monthly_rent': monthly_rent,
                'annual_rent': annual_rent,
                'gross_yield_pct': gross_yield,
                'net_yield_pct': net_yield,
                'price_to_rent_ratio': price_to_rent_ratio,
                'net_cash_flow': net_cash_flow,
                'mortgage_scenarios': mortgage_scenarios,
                'buy_vs_rent_analysis': {
                    'monthly_ownership_cost': monthly_ownership_cost,
                    'monthly_rent': monthly_rent,
                    'buy_vs_rent_ratio': buy_vs_rent_ratio,
                    'recommendation': 'buy' if buy_vs_rent_ratio < 1.0 else 'rent'
                }
            }
        
        return {
            'rental_analysis': rental_analysis,
            'market_summary': {
                'avg_gross_yield': np.mean([data['gross_yield_pct'] for data in rental_analysis.values()]),
                'avg_price_to_rent': np.mean([data['price_to_rent_ratio'] for data in rental_analysis.values()]),
                'locations_analyzed': len(rental_analysis)
            }
        }
    
    def investment_metrics(self, holding_period_years: int = 5,
                          appreciation_rate: float = 0.03,
                          expense_ratio: float = 0.25) -> Dict:
        """
        Calculate comprehensive investment metrics
        
        Args:
            holding_period_years: Investment holding period
            appreciation_rate: Expected annual appreciation rate
            expense_ratio: Operating expenses as ratio of rental income
            
        Returns:
            Dictionary with investment analysis
        """
        investment_analysis = {}
        
        for location in self.locations:
            if location != 'All' and self.location_column in self.data.columns:
                location_data = self.data[self.data[self.location_column] == location]
            else:
                location_data = self.data
            
            if len(location_data) == 0:
                continue
            
            # Get recent price and estimate rent (1% rule if no rental data)
            current_price = location_data[self.price_column].iloc[-1]
            estimated_monthly_rent = current_price * 0.01
            annual_rent = estimated_monthly_rent * 12
            
            # Investment scenarios
            scenarios = {}
            
            for down_payment_pct in [0.20, 0.25, 0.30]:
                down_payment = current_price * down_payment_pct
                loan_amount = current_price - down_payment
                
                # Cash flows over holding period
                cash_flows = [-down_payment]  # Initial investment
                
                for year in range(1, holding_period_years + 1):
                    # Rental income (growing at 2% annually)
                    year_rent = annual_rent * (1.02 ** year)
                    
                    # Operating expenses
                    year_expenses = year_rent * expense_ratio
                    
                    # Mortgage payment (simplified - interest only for estimation)
                    annual_mortgage = loan_amount * 0.07
                    
                    # Net cash flow
                    net_cash_flow = year_rent - year_expenses - annual_mortgage
                    cash_flows.append(net_cash_flow)
                
                # Terminal value (property appreciation + loan paydown)
                terminal_property_value = current_price * (1 + appreciation_rate) ** holding_period_years
                remaining_loan = loan_amount * 0.85  # Assume 15% paydown over period
                terminal_cash_flow = terminal_property_value - remaining_loan
                cash_flows[-1] += terminal_cash_flow
                
                # Calculate IRR (simplified Newton-Raphson method)
                irr = self._calculate_irr(cash_flows)
                
                # Other metrics
                total_cash_invested = down_payment
                total_cash_received = sum(cash_flows[1:])
                total_return = (total_cash_received / total_cash_invested - 1) * 100
                
                scenarios[f'{int(down_payment_pct*100)}%_down'] = {
                    'down_payment': down_payment,
                    'cash_flows': cash_flows,
                    'irr_pct': irr * 100 if irr is not None else None,
                    'total_return_pct': total_return,
                    'total_cash_invested': total_cash_invested,
                    'total_cash_received': total_cash_received
                }
            
            # Market timing indicators
            if len(location_data) >= 12:
                price_series = location_data[self.price_column]
                recent_12m = price_series.iloc[-12:].mean()
                current_price_vs_12m = (current_price / recent_12m - 1) * 100
                
                timing_signals = {
                    'current_vs_12m_avg': current_price_vs_12m,
                    'market_timing_signal': 'overbought' if current_price_vs_12m > 10 else 'oversold' if current_price_vs_12m < -10 else 'neutral'
                }
            else:
                timing_signals = {'note': 'Insufficient data for timing analysis'}
            
            investment_analysis[location] = {
                'current_price': current_price,
                'estimated_annual_rent': annual_rent,
                'scenarios': scenarios,
                'market_timing': timing_signals,
                'assumptions': {
                    'holding_period_years': holding_period_years,
                    'appreciation_rate': appreciation_rate,
                    'expense_ratio': expense_ratio,
                    'rent_growth_rate': 0.02
                }
            }
        
        return investment_analysis
    
    def _calculate_irr(self, cash_flows: List[float], guess: float = 0.1) -> Optional[float]:
        """Calculate Internal Rate of Return using Newton-Raphson method"""
        if len(cash_flows) < 2:
            return None
        
        def npv(rate):
            return sum([cf / (1 + rate) ** i for i, cf in enumerate(cash_flows)])
        
        def npv_derivative(rate):
            return sum([-i * cf / (1 + rate) ** (i + 1) for i, cf in enumerate(cash_flows)])
        
        # Newton-Raphson iterations
        rate = guess
        for _ in range(100):
            npv_val = npv(rate)
            npv_deriv = npv_derivative(rate)
            
            if abs(npv_val) < 1e-6:
                return rate
            
            if abs(npv_deriv) < 1e-10:
                return None
            
            new_rate = rate - npv_val / npv_deriv
            
            if abs(new_rate - rate) < 1e-8:
                return new_rate
            
            rate = new_rate
            
            # Bounds check
            if rate < -0.99 or rate > 10:
                return None
        
        return None
    
    def market_cycle_analysis(self) -> Dict:
        """
        Analyze real estate market cycles
        
        Returns:
            Dictionary with cycle analysis
        """
        cycle_analysis = {}
        
        for location in self.locations:
            if location != 'All' and self.location_column in self.data.columns:
                location_data = self.data[self.data[self.location_column] == location]
            else:
                location_data = self.data
            
            if len(location_data) < 24:  # Need at least 2 years of data
                continue
            
            # Aggregate to monthly data
            location_data = location_data.set_index(self.date_column)
            monthly_prices = location_data[self.price_column].resample('M').mean().dropna()
            
            if len(monthly_prices) < 24:
                continue
            
            # Calculate price momentum and trends
            price_changes = monthly_prices.pct_change().dropna()
            
            # Identify peaks and troughs (simplified)
            rolling_max = monthly_prices.rolling(6, center=True).max()
            rolling_min = monthly_prices.rolling(6, center=True).min()
            
            peaks = monthly_prices[monthly_prices == rolling_max]
            troughs = monthly_prices[monthly_prices == rolling_min]
            
            # Current market phase
            current_price = monthly_prices.iloc[-1]
            recent_6m_max = monthly_prices.iloc[-6:].max()
            recent_6m_min = monthly_prices.iloc[-6:].min()
            
            # Price position within recent range
            if len(monthly_prices) >= 6:
                price_position = (current_price - recent_6m_min) / (recent_6m_max - recent_6m_min) if recent_6m_max > recent_6m_min else 0.5
            else:
                price_position = 0.5
            
            # Trend analysis
            short_term_trend = price_changes.iloc[-3:].mean() if len(price_changes) >= 3 else 0
            medium_term_trend = price_changes.iloc[-12:].mean() if len(price_changes) >= 12 else 0
            long_term_trend = price_changes.iloc[-24:].mean() if len(price_changes) >= 24 else 0
            
            # Market phase classification
            if price_position > 0.8 and short_term_trend > 0:
                market_phase = "Peak/Overheated"
            elif price_position > 0.6 and medium_term_trend > 0:
                market_phase = "Rising/Expansion"
            elif price_position < 0.2 and short_term_trend < 0:
                market_phase = "Trough/Oversold"
            elif price_position < 0.4 and medium_term_trend < 0:
                market_phase = "Declining/Contraction"
            else:
                market_phase = "Stable/Transitioning"
            
            # Volatility analysis
            price_volatility = price_changes.std() * np.sqrt(12)  # Annualized
            avg_volatility = 0.15  # Typical real estate volatility
            volatility_regime = "High" if price_volatility > avg_volatility * 1.5 else "Low" if price_volatility < avg_volatility * 0.5 else "Normal"
            
            cycle_analysis[location] = {
                'current_price': current_price,
                'price_position_in_range': price_position,
                'market_phase': market_phase,
                'trends': {
                    'short_term_3m': short_term_trend,
                    'medium_term_12m': medium_term_trend,
                    'long_term_24m': long_term_trend
                },
                'volatility': {
                    'annualized_volatility': price_volatility,
                    'volatility_regime': volatility_regime
                },
                'cycle_indicators': {
                    'peaks_identified': len(peaks),
                    'troughs_identified': len(troughs),
                    'recent_6m_range': (recent_6m_min, recent_6m_max)
                },
                'data_periods': len(monthly_prices)
            }
        
        return cycle_analysis
    
    def generate_market_report(self) -> Dict:
        """
        Generate comprehensive market report
        
        Returns:
            Dictionary with complete market analysis
        """
        report = {
            'report_date': datetime.now().strftime('%Y-%m-%d'),
            'data_summary': {
                'locations_analyzed': len(self.locations),
                'date_range': self.date_range,
                'total_observations': len(self.data)
            }
        }
        
        # Add all analysis components
        try:
            report['price_trends'] = {}
            for location in self.locations[:5]:  # Limit to first 5 locations
                report['price_trends'][location] = self.price_trend_analysis(location, 'monthly')
        except Exception as e:
            report['price_trends'] = {'error': str(e)}
        
        try:
            report['market_efficiency'] = self.market_efficiency_analysis()
        except Exception as e:
            report['market_efficiency'] = {'error': str(e)}
        
        try:
            report['geographic_analysis'] = self.geographic_analysis()
        except Exception as e:
            report['geographic_analysis'] = {'error': str(e)}
        
        try:
            report['market_cycles'] = self.market_cycle_analysis()
        except Exception as e:
            report['market_cycles'] = {'error': str(e)}
        
        try:
            report['investment_outlook'] = self.investment_metrics()
        except Exception as e:
            report['investment_outlook'] = {'error': str(e)}
        
        # Market summary
        if 'geographic_analysis' in report and 'location_statistics' in report['geographic_analysis']:
            location_stats = report['geographic_analysis']['location_statistics']
            
            report['market_summary'] = {
                'median_price_range': (location_stats['median'].min(), location_stats['median'].max()),
                'price_dispersion_cv': location_stats['median'].std() / location_stats['median'].mean(),
                'most_expensive_location': location_stats['median'].idxmax(),
                'most_affordable_location': location_stats['median'].idxmin(),
                'market_breadth': len(location_stats)
            }
        
        return report
    
    def plot_price_trends(self, locations: List[str] = None, 
                         figsize: Tuple[int, int] = (12, 8)):
        """Plot price trends for multiple locations"""
        if locations is None:
            locations = self.locations[:5]  # First 5 locations
        
        plt.figure(figsize=figsize)
        
        for location in locations:
            trend_data = self.price_trend_analysis(location, 'monthly')
            if 'price_series' in trend_data:
                price_series = trend_data['price_series']
                plt.plot(price_series.index, price_series.values, 
                        label=f"{location} (Return: {trend_data['annualized_return_pct']:.1f}%)", 
                        linewidth=2)
        
        plt.xlabel('Date')
        plt.ylabel('Median Price')
        plt.title('Housing Price Trends by Location')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
    
    def plot_price_distribution(self, figsize: Tuple[int, int] = (10, 6)):
        """Plot distribution of prices across locations"""
        if self.location_column not in self.data.columns:
            return
        
        plt.figure(figsize=figsize)
        
        # Box plot by location
        locations_to_plot = self.locations[:10]  # Limit to 10 locations
        plot_data = []
        plot_labels = []
        
        for location in locations_to_plot:
            location_data = self.data[self.data[self.location_column] == location]
            if len(location_data) > 0:
                plot_data.append(location_data[self.price_column].values)
                plot_labels.append(location)
        
        if plot_data:
            plt.boxplot(plot_data, labels=plot_labels)
            plt.xticks(rotation=45)
            plt.ylabel('Price')
            plt.title('Price Distribution by Location')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()


def example_usage():
    """
    Example usage of the Real Estate Market Analyzer
    """
    # Generate synthetic housing data
    np.random.seed(42)
    
    # Create date range
    start_date = datetime(2020, 1, 1)
    end_date = datetime(2024, 1, 1)
    dates = pd.date_range(start=start_date, end=end_date, freq='M')
    
    # Define locations
    locations = ['Downtown', 'Suburbs', 'Waterfront', 'University District', 'Industrial Area']
    
    # Generate realistic housing data
    housing_data = []
    
    for location in locations:
        # Base price varies by location
        base_prices = {
            'Downtown': 450000,
            'Suburbs': 320000,
            'Waterfront': 650000,
            'University District': 280000,
            'Industrial Area': 220000
        }
        
        base_price = base_prices[location]
        
        for i, date in enumerate(dates):
            # Add trend, seasonality, and noise
            trend = 0.002 * i  # 0.2% monthly growth
            seasonality = 0.02 * np.sin(2 * np.pi * (date.month - 1) / 12)  # Seasonal pattern
            noise = np.random.normal(0, 0.01)  # Random noise
            
            # Location-specific factors
            location_factor = {
                'Downtown': 1.0 + 0.001 * i,  # Faster growth
                'Suburbs': 1.0,
                'Waterfront': 1.0 + 0.0005 * i,  # Moderate growth
                'University District': 1.0 - 0.0002 * i,  # Slower growth
                'Industrial Area': 1.0 - 0.0001 * i
            }[location]
            
            price = base_price * (1 + trend + seasonality + noise) * location_factor
            
            housing_data.append({
                'date': date,
                'location': location,
                'median_price': price,
                'sales_volume': np.random.randint(80, 200),
                'days_on_market': np.random.randint(15, 60),
                'inventory_months': np.random.uniform(2, 8)
            })
    
    # Create DataFrame
    housing_df = pd.DataFrame(housing_data)
    
    # Generate demographic data
    demographic_data = []
    for location in locations:
        demo_base = {
            'Downtown': {'population': 85000, 'median_income': 75000, 'age_median': 32},
            'Suburbs': {'population': 120000, 'median_income': 85000, 'age_median': 42},
            'Waterfront': {'population': 45000, 'median_income': 95000, 'age_median': 48},
            'University District': {'population': 35000, 'median_income': 45000, 'age_median': 25},
            'Industrial Area': {'population': 25000, 'median_income': 55000, 'age_median': 38}
        }
        
        for date in dates[::12]:  # Annual demographic data
            demo_data = demo_base[location].copy()
            demo_data.update({
                'date': date,
                'location': location,
                'unemployment_rate': np.random.uniform(3, 8),
                'college_educated_pct': np.random.uniform(25, 70)
            })
            demographic_data.append(demo_data)
    
    demo_df = pd.DataFrame(demographic_data)
    
    # Generate rental data
    rental_data = []
    for location in locations:
        rent_base = {
            'Downtown': 2200,
            'Suburbs': 1800,
            'Waterfront': 3000,
            'University District': 1400,
            'Industrial Area': 1200
        }
        
        base_rent = rent_base[location]
        
        for date in dates:
            rent = base_rent * (1 + np.random.normal(0.02 * (date.year - 2020), 0.05))
            rental_data.append({
                'date': date,
                'location': location,
                'median_rent': max(rent, 800)  # Minimum rent floor
            })
    
    rental_df = pd.DataFrame(rental_data)
    
    # Generate coordinates data
    coordinates_data = pd.DataFrame({
        'location': locations,
        'latitude': [40.7589, 40.7282, 40.7831, 40.7449, 40.7200],
        'longitude': [-73.9851, -73.7949, -73.9712, -73.9442, -73.8648]
    })
    
    # Initialize analyzer
    analyzer = RealEstateMarketAnalyzer(housing_df, 'date', 'median_price', 'location')
    
    print("=== Real Estate Market Analysis ===\n")
    
    # 1. Price Trend Analysis
    print("=== Price Trend Analysis ===")
    for location in locations[:3]:  # Analyze first 3 locations
        trend_analysis = analyzer.price_trend_analysis(location, 'monthly')
        if 'total_return_pct' in trend_analysis:
            print(f"\n{location}:")
            print(f"  Total Return: {trend_analysis['total_return_pct']:.1f}%")
            print(f"  Annualized Return: {trend_analysis['annualized_return_pct']:.1f}%")
            print(f"  Volatility: {trend_analysis['volatility_pct']:.1f}%")
            print(f"  Current Price: ${trend_analysis['current_price']:,.0f}")
            
            if trend_analysis['momentum']:
                print(f"  Price Momentum: {trend_analysis['momentum']['price_momentum']}")
    
    # 2. Housing Affordability
    print("\n=== Housing Affordability Analysis ===")
    affordability = analyzer.housing_affordability_analysis(demo_df, mortgage_rate=0.07)
    
    if 'affordability_by_location' in affordability:
        for location, metrics in list(affordability['affordability_by_location'].items())[:3]:
            print(f"\n{location}:")
            print(f"  Median Price: ${metrics['median_price']:,.0f}")
            print(f"  Monthly Payment: ${metrics['monthly_payment']:,.0f}")
            
            if 'affordability_index' in metrics:
                print(f"  Affordability Index: {metrics['affordability_index']:.1f}")
                print(f"  Price-to-Income Ratio: {metrics['price_to_income_ratio']:.1f}")
    
    # 3. Market Efficiency
    print("\n=== Market Efficiency Analysis ===")
    efficiency = analyzer.market_efficiency_analysis()
    
    if 'efficiency_by_location' in efficiency:
        for location, metrics in list(efficiency['efficiency_by_location'].items())[:3]:
            print(f"\n{location}:")
            if 'overall_efficiency_score' in metrics:
                print(f"  Efficiency Score: {metrics['overall_efficiency_score']:.2f}")
                print(f"  Market Classification: {metrics['market_classification']}")
            
            if 'autocorrelation' in metrics:
                print(f"  Autocorrelation (lag 1): {metrics['autocorrelation']['lag_1']:.3f}")
            
            if 'market_timing' in metrics:
                print(f"  Volatility Regime: {metrics['market_timing']['volatility_regime']}")
    
    # 4. Geographic Analysis
    print("\n=== Geographic Analysis ===")
    geographic = analyzer.geographic_analysis(coordinates_data)
    
    if 'location_statistics' in geographic:
        stats = geographic['location_statistics']
        print(f"Most Expensive: {stats['median'].idxmax()} (${stats['median'].max():,.0f})")
        print(f"Most Affordable: {stats['median'].idxmin()} (${stats['median'].min():,.0f})")
        
        if 'dispersion_metrics' in geographic:
            print(f"Price Gini Coefficient: {geographic['dispersion_metrics']['price_inequality_gini']:.3f}")
    
    # 5. Rental Market Analysis
    print("\n=== Rental Market Analysis ===")
    rental = analyzer.rental_market_analysis(rental_df)
    
    if 'rental_analysis' in rental:
        for location, metrics in list(rental['rental_analysis'].items())[:3]:
            print(f"\n{location}:")
            print(f"  Purchase Price: ${metrics['purchase_price']:,.0f}")
            print(f"  Monthly Rent: ${metrics['monthly_rent']:,.0f}")
            print(f"  Gross Yield: {metrics['gross_yield_pct']:.1f}%")
            print(f"  Price-to-Rent Ratio: {metrics['price_to_rent_ratio']:.1f}")
            
            if 'buy_vs_rent_analysis' in metrics:
                print(f"  Buy vs Rent Recommendation: {metrics['buy_vs_rent_analysis']['recommendation']}")
    
    # 6. Investment Metrics
    print("\n=== Investment Analysis ===")
    investment = analyzer.investment_metrics(holding_period_years=5)
    
    for location, analysis in list(investment.items())[:2]:
        print(f"\n{location}:")
        print(f"  Current Price: ${analysis['current_price']:,.0f}")
        
        # Show 25% down scenario
        scenario_25 = analysis['scenarios']['25%_down']
        print(f"  25% Down Payment Scenario:")
        print(f"    Down Payment: ${scenario_25['down_payment']:,.0f}")
        if scenario_25['irr_pct']:
            print(f"    IRR: {scenario_25['irr_pct']:.1f}%")
        print(f"    Total Return: {scenario_25['total_return_pct']:.1f}%")
        
        if 'market_timing' in analysis:
            print(f"  Market Timing Signal: {analysis['market_timing'].get('market_timing_signal', 'N/A')}")
    
    # 7. Market Cycle Analysis
    print("\n=== Market Cycle Analysis ===")
    cycles = analyzer.market_cycle_analysis()
    
    for location, cycle_data in list(cycles.items())[:3]:
        print(f"\n{location}:")
        print(f"  Market Phase: {cycle_data['market_phase']}")
        print(f"  Price Position in Range: {cycle_data['price_position_in_range']:.1%}")
        print(f"  Volatility Regime: {cycle_data['volatility']['volatility_regime']}")
        
        trends = cycle_data['trends']
        print(f"  Short-term Trend (3m): {trends['short_term_3m']:.1%}")
        print(f"  Medium-term Trend (12m): {trends['medium_term_12m']:.1%}")


if __name__ == "__main__":
    example_usage()