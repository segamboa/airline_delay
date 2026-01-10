from datetime import datetime
import pandas as pd

def get_min_diff(row):
    fecha_o = datetime.strptime(row['Fecha-O'], '%Y-%m-%d %H:%M:%S')
    fecha_i = datetime.strptime(row['Fecha-I'], '%Y-%m-%d %H:%M:%S')
    min_diff = ((fecha_o - fecha_i).total_seconds())/60
    
    return min_diff

def transform_labels(data, label, threshold_minutes=15):
    data['min_diff'] = data.apply(get_min_diff, axis=1)
    data[label] = data['min_diff'].apply(lambda x: 1 if x > threshold_minutes else 0)
    return pd.DataFrame(data[label])