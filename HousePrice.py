# Import libraries.
import pandas as pd
import streamlit as st
import joblib

st.header("House Price Prediction")
st.write("Predicting House price using the LGBMRegressor")
st.divider()

def predict(sqft_basement: int, yr_built: int, sqft_above: int, sqft_living: int, city: str, statezip: str, model_path):
    # Create a single row data with all the parameters.
    data = {
        'sqft_basement': sqft_basement, 'yr_built': yr_built, 'sqft_above': sqft_above, 
        'sqft_living': sqft_living, 'city': city,
        'statezip': statezip
    }
    df = pd.DataFrame(data, index=[0])
    # load the model.
    model_pipeline = joblib.load(model_path)
    # make prediction
    pred = model_pipeline.predict(df)
    return pred

# Creating a form.
with st.form("houseprice"):
    # Get number input.
    sqft_basement = st.number_input(label= "Basement size in Square feet", min_value=100, max_value= 6000)
    # Get integer input.
    yr_built = st.number_input(label= "Year", step= 1, min_value=1960, max_value= 2026)
    # Get number input.
    sqft_above = st.number_input(label= "Square feet Above", min_value=100, max_value= 6000)
    # Get number input.
    sqft_living = st.number_input(label= "Living Room Square feet", min_value=100, max_value= 6000)
    # Choose the city name
    city = st.selectbox(
        "City",
        options=['Shoreline',
 'Seattle',
 'Kent',
 'Bellevue',
 'Redmond',
 'Maple Valley',
 'North Bend',
 'Lake Forest Park',
 'Sammamish',
 'Auburn',
 'Des Moines',
 'Bothell',
 'Federal Way',
 'Kirkland',
 'Issaquah',
 'Woodinville',
 'Normandy Park',
 'Fall City',
 'Renton',
 'Carnation',
 'Snoqualmie',
 'Duvall',
 'Burien',
 'Covington',
 'Inglewood-Finn Hill',
 'Kenmore',
 'Newcastle',
 'Mercer Island',
 'Black Diamond',
 'Ravensdale',
 'Clyde Hill',
 'Algona',
 'Skykomish',
 'Tukwila',
 'Vashon',
 'Yarrow Point',
 'SeaTac',
 'Medina',
 'Enumclaw',
 'Snoqualmie Pass',
 'Pacific',
 'Beaux Arts Village',
 'Preston',
 'Milton']
    )
    # Choose the statezip code name
    statezip = st.selectbox(
        "StateZip",
        options=['WA 98133',
 'WA 98119',
 'WA 98042',
 'WA 98008',
 'WA 98052',
 'WA 98115',
 'WA 98038',
 'WA 98045',
 'WA 98155',
 'WA 98105',
 'WA 98074',
 'WA 98106',
 'WA 98007',
 'WA 98092',
 'WA 98198',
 'WA 98006',
 'WA 98102',
 'WA 98011',
 'WA 98125',
 'WA 98003',
 'WA 98136',
 'WA 98033',
 'WA 98029',
 'WA 98117',
 'WA 98034',
 'WA 98072',
 'WA 98023',
 'WA 98107',
 'WA 98166',
 'WA 98116',
 'WA 98024',
 'WA 98055',
 'WA 98077',
 'WA 98027',
 'WA 98059',
 'WA 98075',
 'WA 98014',
 'WA 98065',
 'WA 98199',
 'WA 98053',
 'WA 98058',
 'WA 98122',
 'WA 98103',
 'WA 98112',
 'WA 98005',
 'WA 98118',
 'WA 98177',
 'WA 98004',
 'WA 98019',
 'WA 98144',
 'WA 98168',
 'WA 98001',
 'WA 98056',
 'WA 98146',
 'WA 98028',
 'WA 98148',
 'WA 98057',
 'WA 98040',
 'WA 98010',
 'WA 98051',
 'WA 98031',
 'WA 98109',
 'WA 98030',
 'WA 98126',
 'WA 98032',
 'WA 98178',
 'WA 98288',
 'WA 98108',
 'WA 98070',
 'WA 98188',
 'WA 98002',
 'WA 98039',
 'WA 98022',
 'WA 98068',
 'WA 98047',
 'WA 98050',
 'WA 98354']
    )
    submit = st.form_submit_button("Submit")

model_path = "lgbregressor_pipeline.joblib"
if submit:
    pred_price = predict(sqft_basement, yr_built, sqft_above, sqft_living, city, statezip, model_path).item()
    st.write(f"Price of House: {round(pred_price, 2)}")
