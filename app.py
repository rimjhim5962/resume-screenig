import os
import re
import pickle
import PyPDF2
import docx
import streamlit as st

BASE_DIR = os.path.dirname(__file__)


def load_models():
    clf = None
    tfidf = None

    try:
        with open(os.path.join(BASE_DIR, 'clf.pkl'), 'rb') as f:
            clf = pickle.load(f)
    except Exception as e:
        st.error(f'Could not load classifier: {e}')

    try:
        with open(os.path.join(BASE_DIR, 'tfidf.pkl'), 'rb') as f:
            tfidf = pickle.load(f)
    except Exception as e:
        st.error(f'Could not load vectorizer: {e}')

    return clf, tfidf


@st.cache_resource
def get_models():
    return load_models()


def clean_resume(text):
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'RT|cc', ' ', text)
    text = re.sub(r'#\S+', ' ', text)
    text = re.sub(r'@\S+', ' ', text)
    punctuation = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
    text = re.sub(r'[%s]' % re.escape(punctuation), ' ', text)
    text = re.sub(r'[^\x00-\x7f]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def extract_resume_text(uploaded_file):
    text = ''

    if uploaded_file.type == 'application/pdf':
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + '\n'

    elif uploaded_file.type == 'application/vnd.openxmlformats-officedocument.wordprocessingml.document':
        doc = docx.Document(uploaded_file)
        for para in doc.paragraphs:
            text += para.text + '\n'

    elif uploaded_file.type == 'text/plain':
        text = uploaded_file.read().decode('utf-8', errors='ignore')

    else:
        text = uploaded_file.read().decode('utf-8', errors='ignore')

    return text.strip()


def predict_category(resume_text, clf, tfidf):
    if not resume_text:
        return None, 'Empty Resume'

    cleaned = clean_resume(resume_text)
    if not cleaned:
        return None, 'Empty resume after cleaning'

    features = tfidf.transform([cleaned])
    prediction_id = clf.predict(features)[0]

    category_mapping = {
        6: 'Data Science',
        12: 'HR',
        0: 'Advocate',
        1: 'Arts',
        24: 'Web Designing',
        16: 'Mechanical Engineer',
        22: 'Sales',
        14: 'Health and Fitness',
        5: 'Civil Engineer',
        15: 'Java Developer',
        4: 'Business Analyst',
        21: 'SAP Developer',
        2: 'Automation Testing',
        11: 'Electrical Engineering',
        18: 'Operations Manager',
        20: 'Python Developer',
        8: 'DevOps Engineer',
        17: 'Network Security Engineer',
        19: 'PMO',
        7: 'Database',
        13: 'Hadoop',
        10: 'ETL Developer',
        9: 'DotNet Developer',
        3: 'Blockchain',
        23: 'Testing'
    }

    return prediction_id, category_mapping.get(prediction_id, 'Unknown')


st.set_page_config(page_title='Simple Resume Screening', layout='wide')

st.markdown(
    """
    <style>
        body, .stApp {
            background: #0F172A;
            color: #F8FAFC;
        }

        .css-18e3th9, .css-1d391kg, .css-1y0tads, .css-1d391kg {
            background: #1E293B !important;
            color: #F8FAFC !important;
            border-radius: 18px !important;
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.35) !important;
        }

        .stButton>button {
            background-color: #3B82F6 !important;
            color: #F8FAFC !important;
            border: 1px solid transparent !important;
            border-radius: 12px !important;
            font-weight: 600;
            padding: 10px 18px !important;
        }

        .stButton>button:hover {
            background-color: #2563EB !important;
        }

        .css-1w0nxf5, .css-1dlfre7, textarea, .stTextInput>div>div>input, .stTextArea textarea {
            background: #0F172A !important;
            color: #F8FAFC !important;
            border: 1px solid #334155 !important;
            border-radius: 12px !important;
        }

        .stTextInput label, .stTextArea label, .stMarkdown, .css-1eshowv {
            color: #F8FAFC !important;
        }

        .stAlert {
            background-color: #1E293B !important;
            color: #F8FAFC !important;
            border: 1px solid #334155 !important;
        }

        .stAlertSuccess {
            background-color: #022c22 !important;
            color: #F8FAFC !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title('📄 Simple Resume Screening')
st.write('Upload a resume file or paste plain text in the box below, then click Predict.')

uploaded_file = st.file_uploader('Upload Resume', type=['pdf', 'docx', 'txt'])

extracted_text = ''
if uploaded_file is not None:
    extracted_text = extract_resume_text(uploaded_file)
    if extracted_text:
        st.success('✅ Resume text extracted successfully.')
    else:
        st.warning('Uploaded file could not be parsed. You can also paste the resume text below.')

resume_text = st.text_area('Resume text', value=extracted_text, height=300)

if st.button('📊 Predict Category'):
    if not resume_text.strip():
        st.error('Please upload a resume file or paste your resume text.')
    else:
        clf, tfidf = get_models()
        if clf is None or tfidf is None:
            st.error('Model files are not available. Please make sure clf.pkl and tfidf.pkl exist.')
        else:
            prediction_id, category = predict_category(resume_text, clf, tfidf)
            if prediction_id is None:
                st.error(category)
            else:
                result_container = st.container()
                text_container = st.container()

                with result_container:
                    st.subheader('📌 Predicted Job Category')
                    st.success(category)

                with text_container:
                    st.subheader('📄 Resume Text Used for Prediction')
                    st.text_area('Processed Resume Text', resume_text, height=220)
