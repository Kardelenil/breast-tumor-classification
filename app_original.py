from pathlib import Path
import streamlit as st
import pandas as pd
import joblib
root=Path(__file__).resolve().parent
model,threshold,features=joblib.load(root/'model.joblib')
data=pd.read_csv(root/'breast_cancer.csv')
st.title('Breast tumor classification — research demo')
st.warning('Educational prototype only. Not for clinical diagnosis or medical decisions.')
i=st.number_input('Example dataset row',0,len(data)-1,0)
with st.form('measurements'):
 values={f:st.number_input(f,value=float(data.loc[i,f]),format='%.6f',key=f'{i}-{f}') for f in features}
 submit=st.form_submit_button('Classify')
if submit:
 p=model.predict_proba(pd.DataFrame([values],columns=features))[0,1]
 st.write('Model output:', 'Malignant' if p>=threshold else 'Benign')
 st.write(f'Model score: {p:.3f}; threshold: {threshold:.2f}. Not a calibrated clinical probability.')
st.dataframe(pd.read_csv(root/'results/metrics.csv'))
