from pathlib import Path
import pickle

import pandas as pd
import streamlit as st

st.set_page_config(page_title='Loan Approval Dashboard', layout='centered')
st.title('Loan Approval & Lender Recommendation')
st.caption('BUS 458 Final Case Study | Educational model demonstration')

@st.cache_resource
def load_model():
    with (Path(__file__).resolve().parent / 'my_model.pkl').open('rb') as file:
        return pickle.load(file)

model = load_model()
payouts = {'A': 250, 'B': 350, 'C': 150}

with st.form('applicant'):
    st.subheader('Applicant information')
    fico = st.number_input('FICO score', min_value=300, max_value=850, value=634)
    fico_group = st.selectbox('FICO score group', ['poor', 'fair', 'good', 'very_good', 'excellent'], index=1, format_func=lambda x: x.replace('_', ' ').title(), help='Select the credit score group recorded for the applicant.')
    income = st.number_input('Monthly gross income ($)', min_value=0.0, value=5153.50, step=100.0)
    housing = st.number_input('Monthly housing payment ($)', min_value=0.0, value=1669.0, step=100.0)
    loan = st.number_input('Requested loan amount ($)', min_value=0.0, value=44000.0, step=1000.0)
    reason = st.selectbox('Loan reason', ['cover_an_unexpected_cost', 'credit_card_refinancing', 'debt_conslidation', 'home_improvement', 'major_purchase', 'other'], format_func=lambda x: x.replace('debt_conslidation', 'debt_consolidation').replace('_', ' ').title())
    employment = st.selectbox('Employment status', ['full_time', 'part_time', 'unemployed'], format_func=lambda x: x.replace('_', ' ').title())
    sector = st.selectbox('Employment sector', ['Unknown', 'communication_services', 'consumer_discretionary', 'consumer_staples', 'energy', 'financials', 'health_care', 'industrials', 'information_technology', 'materials', 'real_estate', 'utilities'], format_func=lambda x: x.replace('_', ' ').title())
    bankruptcy = st.radio('Previous bankruptcy or foreclosure?', [0, 1], format_func=lambda x: 'Yes' if x else 'No', horizontal=True)
    submitted = st.form_submit_button('Compare lenders')

if submitted:
    applicant = {
        'Reason': reason,
        'Requested_Loan_Amount': loan,
        'FICO_score': fico,
        'Fico_Score_group': fico_group,
        'Employment_Status': employment,
        'Employment_Sector': sector,
        'Monthly_Gross_Income': income,
        'Monthly_Housing_Payment': housing,
        'Ever_Bankrupt_or_Foreclose': bankruptcy,
    }
    rows = pd.DataFrame([{**applicant, 'Lender': lender} for lender in payouts])
    # Use all dummy columns before aligning to the training schema. The omitted
    # reference categories are represented by zeros, just as in training.
    encoded = pd.get_dummies(rows).reindex(columns=model.feature_names_in_, fill_value=0)
    probs = model.predict_proba(encoded)[:, 1]
    results = pd.DataFrame({'Lender': list(payouts), 'Approval probability': probs,
                            'Payout if approved': list(payouts.values())})
    results['Expected payout'] = results['Approval probability'] * results['Payout if approved']
    results = results.sort_values('Expected payout', ascending=False).reset_index(drop=True)
    best = results.iloc[0]
    st.subheader('Recommended lender')
    cols = st.columns(3)
    cols[0].metric('Lender', best['Lender'])
    cols[1].metric('Approval probability', f"{best['Approval probability']:.1%}")
    cols[2].metric('Expected payout', f"${best['Expected payout']:,.2f}")
    st.caption('Expected payout = predicted approval probability × payout if approved.')
    display = results.copy()
    display['Approval probability'] = display['Approval probability'].map(lambda x: f'{x:.2%}')
    for col in ['Payout if approved', 'Expected payout']:
        display[col] = display[col].map(lambda x: f'${x:,.2f}')
    st.dataframe(display, hide_index=True, use_container_width=True)
    st.bar_chart(results.set_index('Lender')['Expected payout'])
    st.caption('Estimates are not guarantees of approval or revenue. This classroom prototype is not intended for actual lending decisions. Use hypothetical applicant information only.')
