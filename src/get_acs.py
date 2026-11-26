from folktables import ACSDataSource
import sys
for st in sys.argv[1:]:
    df = ACSDataSource(survey_year="2018", horizon="1-Year", survey="person", root_dir="data/raw").get_data(states=[st], download=True)
    df.to_pickle(f"data/{st.lower()}2018.pkl"); print(st, df.shape)
