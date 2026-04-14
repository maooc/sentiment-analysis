import pandas as pd
import numpy as np
from scipy import stats

def load_sentiment_data(file_path='data/sentiment_data.csv'):
    df = pd.read_csv(file_path)
    df['review_date'] = pd.to_datetime(df['review_date'])
    return df

def calculate_sentiment_metrics(df):
    df['helpful_ratio'] = df['helpful_votes'] / (df['total_votes'] + 1)
    
    df_sorted = df.sort_values(['product_id', 'review_date'])
    
    df_sorted['sentiment_ma'] = df_sorted.groupby('product_id')['sentiment_score'].transform(
        lambda x: x.rolling(window=3, min_periods=1).mean()
    )
    
    df_sorted['sentiment_shifted'] = df_sorted.groupby('product_id')['sentiment_score'].shift(1)
    
    df_sorted['sentiment_diff'] = df_sorted['sentiment_score'] - df_sorted['sentiment_shifted']
    
    df_sorted['sentiment_diff'] = df_sorted['sentiment_diff'].fillna(0)
    
    df_sorted['sentiment_adjusted'] = df_sorted['sentiment_score'] + df_sorted['sentiment_diff'] * 0.5
    
    df_sorted['sentiment_adjusted'] = df_sorted['sentiment_adjusted'].clip(0, 1)
    
    df = df_sorted.sort_index()
    
    df['sentiment_category'] = pd.cut(
        df['sentiment_adjusted'],
        bins=[0, 0.3, 0.7, 1.0],
        labels=['negative', 'neutral', 'positive']
    )
    
    return df

def analyze_text_features(df):
    df['avg_word_length'] = df['char_count'] / df['word_count']
    
    df['text_complexity'] = (
        df['word_count'] * 0.3 + 
        df['char_count'] * 0.001 + 
        df['avg_word_length'] * 2
    )
    
    return df

def calculate_product_sentiment_scores(df):
    product_scores = df.groupby('product_id').agg({
        'sentiment_score': ['mean', 'std', 'count'],
        'rating': 'mean',
        'helpful_ratio': 'mean'
    }).reset_index()
    
    product_scores.columns = ['product_id', 'avg_sentiment', 'sentiment_std', 
                               'review_count', 'avg_rating', 'avg_helpful_ratio']
    
    product_scores['sentiment_std'] = product_scores['sentiment_std'].fillna(0)
    
    product_scores_sorted = product_scores.sort_values('review_count', ascending=False)
    
    product_scores_sorted['rank'] = range(1, len(product_scores_sorted) + 1)
    
    product_scores_sorted['weight'] = 1 / (product_scores_sorted['rank'] + 1)
    
    total_weight = product_scores_sorted['weight'].sum()
    product_scores_sorted['weight_normalized'] = product_scores_sorted['weight'] / total_weight
    
    weighted_sentiment = (
        product_scores_sorted['avg_sentiment'] * product_scores_sorted['weight_normalized']
    ).sum()
    
    product_scores_sorted['weighted_avg_sentiment'] = weighted_sentiment
    
    product_scores_sorted['sentiment_deviation'] = (
        product_scores_sorted['avg_sentiment'] - weighted_sentiment
    ) * product_scores_sorted['weight_normalized']
    
    product_scores = product_scores_sorted.sort_values('product_id')
    
    product_scores['confidence_score'] = (
        product_scores['review_count'] / product_scores['review_count'].max()
    ) * (1 - product_scores['sentiment_std'])
    
    return product_scores

def analyze_temporal_sentiment(df):
    df['month'] = df['review_date'].dt.to_period('M')
    
    monthly_sentiment = df.groupby(['product_id', 'month']).agg({
        'sentiment_score': 'mean',
        'rating': 'mean',
        'review_id': 'count'
    }).reset_index()
    
    monthly_sentiment.columns = ['product_id', 'month', 'avg_sentiment', 
                                  'avg_rating', 'review_count']
    
    monthly_sentiment['month'] = monthly_sentiment['month'].astype(str)
    
    return monthly_sentiment

def calculate_sentiment_volatility(df):
    df_sorted = df.sort_values(['product_id', 'review_date'])
    
    volatility_results = []
    
    for product_id in df_sorted['product_id'].unique():
        product_data = df_sorted[df_sorted['product_id'] == product_id].copy()
        
        if len(product_data) > 1:
            sentiment_values = product_data['sentiment_score'].values
            
            rolling_window = min(5, len(sentiment_values))
            
            if rolling_window > 1:
                volatility_series = pd.Series(sentiment_values).rolling(
                    window=rolling_window, min_periods=2
                ).std()
                
                avg_volatility = volatility_series.mean()
            else:
                avg_volatility = 0
            
            volatility_results.append({
                'product_id': product_id,
                'sentiment_volatility': avg_volatility,
                'review_count': len(product_data)
            })
    
    return pd.DataFrame(volatility_results)

def analyze_category_sentiment(df):
    category_stats = df.groupby('category').agg({
        'sentiment_score': ['mean', 'std', 'median'],
        'rating': ['mean', 'std'],
        'helpful_votes': ['sum', 'mean'],
        'review_id': 'count'
    }).round(4)
    
    category_stats.columns = ['_'.join(col).strip() for col in category_stats.columns.values]
    category_stats = category_stats.reset_index()
    
    category_stats['sentiment_consistency'] = 1 - category_stats['sentiment_score_std']
    
    return category_stats

def calculate_user_sentiment_profile(df):
    user_profiles = df.groupby('user_id').agg({
        'sentiment_score': ['mean', 'std', 'count'],
        'rating': ['mean', 'std'],
        'helpful_ratio': 'mean',
        'verified_purchase': 'sum'
    }).reset_index()
    
    user_profiles.columns = ['user_id', 'avg_sentiment', 'sentiment_std', 
                              'review_count', 'avg_rating', 'rating_std',
                              'avg_helpful_ratio', 'verified_count']
    
    user_profiles['sentiment_std'] = user_profiles['sentiment_std'].fillna(0)
    user_profiles['rating_std'] = user_profiles['rating_std'].fillna(0)
    
    user_profiles_sorted = user_profiles.sort_values('review_count', ascending=False)
    
    user_profiles_sorted['user_percentile'] = user_profiles_sorted['review_count'].rank(pct=True)
    
    user_profiles_sorted['sentiment_normalized'] = (
        user_profiles_sorted['avg_sentiment'] - user_profiles_sorted['avg_sentiment'].mean()
    ) / (user_profiles_sorted['avg_sentiment'].std() + 0.001)
    
    user_profiles_sorted['rating_normalized'] = (
        user_profiles_sorted['avg_rating'] - user_profiles_sorted['avg_rating'].min()
    ) / (user_profiles_sorted['avg_rating'].max() - user_profiles_sorted['avg_rating'].min() + 0.001)
    
    user_profiles = user_profiles_sorted
    
    user_profiles['user_reliability'] = (
        user_profiles['verified_count'] / user_profiles['review_count']
    ) * (1 - user_profiles['sentiment_std']) * user_profiles['avg_helpful_ratio']
    
    return user_profiles

def identify_sentiment_outliers(df):
    z_scores_sentiment = np.abs(stats.zscore(df['sentiment_score']))
    z_scores_rating = np.abs(stats.zscore(df['rating']))
    
    df['is_sentiment_outlier'] = z_scores_sentiment > 2.5
    df['is_rating_outlier'] = z_scores_rating > 2.5
    
    df['is_combined_outlier'] = df['is_sentiment_outlier'] & df['is_rating_outlier']
    
    return df

def calculate_sentiment_trend(df):
    df_sorted = df.sort_values('review_date')
    
    df_sorted['date_numeric'] = (df_sorted['review_date'] - df_sorted['review_date'].min()).dt.days
    
    trend_results = []
    
    for product_id in df_sorted['product_id'].unique():
        product_data = df_sorted[df_sorted['product_id'] == product_id]
        
        if len(product_data) > 2:
            x = product_data['date_numeric'].values
            y = product_data['sentiment_score'].values
            
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
            
            trend_results.append({
                'product_id': product_id,
                'trend_slope': slope,
                'trend_intercept': intercept,
                'trend_r_squared': r_value ** 2,
                'trend_p_value': p_value,
                'trend_direction': 'improving' if slope > 0.001 else ('declining' if slope < -0.001 else 'stable')
            })
    
    return pd.DataFrame(trend_results)

def analyze_verified_impact(df):
    verified_stats = df.groupby('verified_purchase').agg({
        'sentiment_score': ['mean', 'std', 'count'],
        'rating': ['mean', 'std'],
        'helpful_ratio': 'mean'
    }).round(4)
    
    verified_stats.columns = ['_'.join(col).strip() for col in verified_stats.columns.values]
    verified_stats = verified_stats.reset_index()
    
    return verified_stats

def generate_sentiment_report(df):
    report = {
        'total_reviews': len(df),
        'avg_sentiment': df['sentiment_score'].mean(),
        'avg_rating': df['rating'].mean(),
        'sentiment_distribution': df['sentiment_category'].value_counts().to_dict(),
        'verified_purchase_rate': df['verified_purchase'].mean(),
        'avg_helpful_ratio': df['helpful_ratio'].mean(),
        'products_analyzed': df['product_id'].nunique(),
        'categories_analyzed': df['category'].nunique(),
        'users_analyzed': df['user_id'].nunique()
    }
    
    return report
