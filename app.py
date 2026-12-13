import re
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PowerTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score


def extractBrand(x):
    word_list = x.split()
    return word_list[0];


def extract(x):

    if pd.isna(x):
        return np.nan
    parts = str(x).strip().split()
    if not parts:
        return np.nan
    return pd.to_numeric(parts[0],errors='coerce')


def extract_torque(x):

    if pd.isna(x):
        return pd.Series([np.nan, np.nan, np.nan])

    x = str(x).lower().replace(',', '').strip()

    # 1. Extract torque value
    torque_match = re.search(r'\d+\.?\d*', x)

    if not torque_match:
        return pd.Series([np.nan, np.nan, np.nan])

    torque = float(torque_match.group())

    # 2. Convert torque into Nm
    if 'kgm' in x:
        torque = torque * 9.80665

    # 3. Extract RPM values
    rpm_part = re.search(r'(?:@|at)\s*(.*)', x)

    if not rpm_part:
        return pd.Series([torque, np.nan, np.nan])

    rpm_values = re.findall(r'\d+\.?\d*', rpm_part.group(1))

    if not rpm_values:
        return pd.Series([torque, np.nan, np.nan])

    rpm_values = [float(i) for i in rpm_values]

    rpm_min = min(rpm_values)
    rpm_max = max(rpm_values)

    return pd.Series([torque, rpm_min, rpm_max])


@st.cache_resource
def train_model():
    df = pd.read_csv('used_cars.csv')
    df['seats'] = df['seats'].fillna(5)
    df['name'] = df['name'].apply(extractBrand)
    for col in ['max_power', 'mileage', 'engine']:
        df[col] = df[col].apply(extract)
    df[['torque_Nm', 'rpm_min', 'rpm_max']] = df['torque'].apply(extract_torque)
    df['car_age'] = 2026 - df['year']
    df = df.drop(columns=['torque', 'year'])
    df['rpm_Avg'] = (df['rpm_min'] + df['rpm_max']) / 2
    df['avg_power'] = (df['torque_Nm'] * df['rpm_Avg']) / 7127
    counts = df['name'].value_counts()
    rare_brands = counts[counts < 20].index
    df['name'] = df['name'].replace(rare_brands, 'Others')
    for col in ['max_power', 'mileage', 'engine', 'avg_power', 'torque_Nm', 'rpm_min', 'rpm_max', 'rpm_Avg']:
        df[col] = df[col].fillna(df[col].median())
    df3 = df.drop(columns=['rpm_min', 'rpm_max', 'avg_power'])

    trf3 = ColumnTransformer(
        transformers=[
            (
                'km',
                PowerTransformer(method='yeo-johnson'),
                ['km_driven', 'mileage', 'engine', 'max_power', 'seats', 'torque_Nm','rpm_Avg', 'car_age'],
            ),
            (
                'fuel',
                OneHotEncoder(handle_unknown='ignore', sparse_output=False),
                ['name', 'fuel', 'seller_type'],
            ),
            (
                'oe',
                OrdinalEncoder(
                    categories=[
                        ['Manual', 'Automatic'],
                        [
                            'Fourth & Above Owner',
                            'Third Owner',
                            'Second Owner',
                            'First Owner',
                            'Test Drive Car',
                        ],
                    ],
                    handle_unknown='use_encoded_value',
                    unknown_value=-1,
                ),
                ['transmission', 'owner'],
            ),
        ],
        remainder='passthrough',
    )
    pipe8 = Pipeline(
        steps=[
            ('preprocessor', trf3),
            ('regressor', LinearRegression())
        ]
    )
    X_train5, X_test5, Y_train5, Y_test5 = train_test_split(
        df3.drop(columns=['selling_price']), df3['selling_price'], test_size=0.2, random_state=41)
    pipe8.fit(X_train5, Y_train5)
    return pipe8, df3, r2_score(Y_test5, pipe8.predict(X_test5))


st.title('Used Car Price Predictor')
model, data, score = train_model()
st.caption(f'Linear Regression, test R²: {score:.3f}')

row = {}
left, right = st.columns(2)
with left:
    for col, label in [('name', 'Brand'), ('fuel', 'Fuel'), ('seller_type', 'Seller type'),
                       ('transmission', 'Transmission'), ('owner', 'Owner')]:
        row[col] = st.selectbox(label, sorted(data[col].unique()))
    row['car_age'] = 2026 - st.number_input('Manufacturing year', 1980, 2026, 2016)
    row['km_driven'] = st.number_input('KM driven', 0, 3000000, 50000, step=1000)
with right:
    for col, label in [('mileage', 'Mileage (kmpl)'), ('engine', 'Engine (CC)'),
                       ('max_power', 'Max power (bhp)'), ('seats', 'Seats'),
                       ('torque_Nm', 'Torque (Nm)'), ('rpm_Avg', 'Torque RPM (average)')]:
        row[col] = st.number_input(label, min_value=0.0, value=float(data[col].median()))

if st.button('Predict price'):
    price = model.predict(pd.DataFrame([row]))[0]
    if price <= 0:
        st.warning('In values ke liye model sahi estimate nahi de pa raha. Inputs check karo.')
    else:
        st.success(f'Estimated price: ₹{price:,.0f}')
