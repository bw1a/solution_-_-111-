import pandas as pd
import numpy as np
import os
import glob
import matplotlib.pyplot as plt

np.random.seed(42)

def load_data(data_dir):
    print(f"Загрузка данных из: {data_dir}")
    parquet_files = glob.glob(os.path.join(data_dir, '**', '*.parquet'), recursive=True)
    
    dfs = []
    for file in parquet_files:
        try:
            df_part = pd.read_parquet(file)
            dfs.append(df_part)
        except:
            pass
    
    df = pd.concat(dfs, ignore_index=True)
    print(f"Загружено строк: {len(df):,}")
    return df


def main():    
    data_directory = r'C:\Users\chilo\OneDrive\Desktop\354'
    
    df = load_data(data_directory)
    
    df['researchdate'] = pd.to_datetime(df['researchdate']).dt.date
    df = df[(df['BrandinDelivery'] == 1) & 
            (df['CategoryNameDelivery'].notna()) & 
            (df['CategoryNameDelivery'] != '')].copy()
    
    df = df.rename(columns={'CategoryNameDelivery': 'CategoryDelivery'})
    df['Weight'] = df['Weight'].astype(float)
    
    print(f"После фильтрации: {len(df):,} строк\n")

    ots = df.groupby(['SubjectID', 'researchdate', 'BrandID', 'CategoryDelivery', 'Brand']).agg(
        count_rows=('QueryText', 'count'),
        Weight=('Weight', 'first')
    ).reset_index()
    
    ots['daily_ots'] = ots['Weight'] * ots['count_rows']
    
    anomalies = []
    for name, group in ots.groupby(['researchdate', 'BrandID', 'CategoryDelivery']):
        if len(group) < 5:
            continue
        values = group['daily_ots'].values
        q1 = np.percentile(values, 25)
        q3 = np.percentile(values, 75)
        iqr = q3 - q1
        threshold = q3 + 3 * iqr
        
        mask = (group['daily_ots'] > threshold) & (group['daily_ots'] >= 15)
        
        for _, row in group[mask].iterrows():
            anomalies.append({
                'SubjectID': row['SubjectID'],
                'researchdate': row['researchdate'],
                'BrandID': row['BrandID'],
                'Brand': row['Brand'],
                'CategoryDelivery': row['CategoryDelivery'],
                'daily_ots': float(row['daily_ots']),
                'score': float(row['daily_ots']),
                'threshold': float(threshold),
                'reason': f'daily_ots={row["daily_ots"]:.1f} > threshold={threshold:.1f}'
            })
    
    anomaly_reasons = pd.DataFrame(anomalies)
    anomalies_final = anomaly_reasons[['SubjectID', 'researchdate']].drop_duplicates()

    os.makedirs('output/plots', exist_ok=True)
    
    try:
        anomalies_final.to_csv('output/anomalies.csv', index=False, encoding='utf-8')
        anomaly_reasons.to_csv('output/anomaly_reasons.csv', index=False, encoding='utf-8')
        print(" Файлы успешно сохранены!")
    except Exception as e:
        print(f" Ошибка сохранения: {e}")
        with open('output/anomalies.csv', 'w', encoding='utf-8') as f:
            anomalies_final.to_csv(f, index=False)
        with open('output/anomaly_reasons.csv', 'w', encoding='utf-8') as f:
            anomaly_reasons.to_csv(f, index=False)
        print(" Сохранено альтернативным способом")
    
    print(f"\n Аномальных (респондент-день): {len(anomalies_final)}")
    print(f" Причин аномалий: {len(anomaly_reasons)}")
    print("Проверь папку output/")


if __name__ == "__main__":
    main()