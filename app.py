"""RoleLens local resume classifier. Only load trusted pickle files."""
from functools import lru_cache
from pathlib import Path
from io import BytesIO
import re
import unicodedata
import pickle
import string
import zipfile
import pymupdf
from defusedxml import ElementTree
from flask import Flask, jsonify, render_template, request
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 6 * 1024 * 1024
ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models_8_categories'
lemma = WordNetLemmatizer()

@lru_cache(maxsize=50000)
def noun(word):
    return lemma.lemmatize(word)

@lru_cache(maxsize=1)
def stop_words():
    return set(stopwords.words('english'))

def clean(text):
    if not isinstance(text, str):
        return ""
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(noun(w) for w in text.split() if w not in stop_words())

@lru_cache(maxsize=1)
def artifacts():
    missing = [n+'.pkl' for n in ('model','scale','tfidf','mapping') if not (MODELS/(n+'.pkl')).is_file()]
    if missing:
        raise RuntimeError('Missing ' + ', '.join(missing) + '. Run python app.py --prepare to train on the new CSV.')
    def load(name):
        try:
            with (MODELS / (name+'.pkl')).open('rb') as f:
                return pickle.load(f)
        except Exception as exc:
            raise RuntimeError(f'Cannot load {name}.pkl ({type(exc).__name__}). Use the same Python environment you trained with.') from exc
    tf, sc, nb, names = map(load, ['tfidf','scale','model','mapping'])
    if not (len(tf.vocabulary_) == sc.n_features_in_ == nb.n_features_in_ and set(names)==set(nb.classes_)):
        raise RuntimeError('Feature counts or labels differ. Export all four files from the same training run.')
    return tf, sc, nb, names


# Extract details from the ORIGINAL text. Cleaning would strip @, + and #.
EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@[\w-]+(?:\.[\w-]+)*\.[a-zA-Z]{2,24}\b")
PHONE = re.compile(r"(?<!\w)(?:\+?[0-9][0-9 ().\-]{7,23}[0-9])(?!\w)")
HEADINGS = re.compile(r"\b(?:resume|curriculum|vitae|contact|summary|professional|profile|technical|skills?|education|experience|projects?|objective|career|certifications?|address|languages?|phone|email|linkedin|github|mobile|university|college|bachelor|master|developer|engineering|engineer|scientist|analyst|data|designer|manager|intern|internship|full\s*stack|devops|python|java|cyber|security|software|technology|consultant|student|hyderabad|india|about|work|portfolio|personal|details|specialist|applications?|artificial|intelligence|machine|learning|cloud|programming|contact|years?)\b",re.I)
SKILLS = """Python|Java|JavaScript|TypeScript|C++|C#|.NET|ASP.NET|PHP|Ruby|Scala|Kotlin|Swift|Rust|Golang|SQL|MySQL|PostgreSQL|MongoDB|SQLite|Oracle|Redis|NoSQL|HTML|CSS|React|Angular|Vue.js|Node.js|Express.js|Spring Boot|Hibernate|Django|Flask|FastAPI|REST API|GraphQL|Bootstrap|Tailwind CSS|Pandas|NumPy|SciPy|Matplotlib|Seaborn|Plotly|Scikit-learn|TensorFlow|Keras|PyTorch|OpenCV|Machine Learning|Deep Learning|Artificial Intelligence|Data Science|Data Analysis|Data Visualization|Statistics|NLP|Computer Vision|Generative AI|LLM|RAG|LangChain|LangGraph|LlamaIndex|Hugging Face|Transformers|FAISS|ChromaDB|Pinecone|Prompt Engineering|BERT|GPT|OpenAI|Gemini|Groq|TF-IDF|Naive Bayes|XGBoost|Power BI|Tableau|Excel|DAX|Power Query|VBA|ETL|Spark|PySpark|Hadoop|Kafka|Airflow|Snowflake|Databricks|BigQuery|AWS|Azure|GCP|Docker|Kubernetes|Jenkins|Terraform|Ansible|Linux|Git|GitHub|GitLab|CI/CD|DevOps|Bash|PowerShell|Selenium|Postman|Jira|Agile|Scrum|Cybersecurity|Network Security|Penetration Testing|SIEM|SOC|Wireshark|Nmap|Kali Linux|Burp Suite|Splunk|Streamlit|PowerPoint""".split('|')
ALIASES = {
    'Power BI':r'power\s*bi', 'Scikit-learn':r'scikit[ -]?learn|sklearn',
    'NLP':r'nlp|natural language processing','LLM':r'llms?|large language models?',
    'RAG':r'rag|retrieval[ -]augmented generation','Generative AI':r'generative ai|gen\s?ai',
    'GCP':r'gcp|google cloud(?: platform)?','AWS':r'aws|amazon web services',
    'REST API':r'rest(?:ful)?\s*apis?', 'Node.js':r'node\.?js','React':r'react(?:\.?js)?',
    'Cybersecurity':r'cyber\s?security','PostgreSQL':r'postgres(?:ql)?',
    'JavaScript':r'java\s?script','TF-IDF':r'tf[ -]?idf','CI/CD':r'ci\s*/\s*cd',
    'Vue.js':r'vue(?:\.?js)?','Express.js':r'express\.?js','Kubernetes':r'kubernetes|k8s'
}
patterns = [(name,re.compile(r'(?<![\w])(?:'+ALIASES.get(name,re.escape(name))+r')(?![\w+#])',re.I)) for name in SKILLS]

def find_name(lines):
    for raw in lines[:18]:
        line = re.split(r'\||•|·|@|,|/|:?\s+(?:email|phone|mobile|linkedin|github)\b|\s+[-–—]\s+|\s{2,}',raw,1,flags=re.I)[0].strip()
        line = re.sub(r'^(?:(?:candidate|full)\s+)?name\s*[:\-]?\s*','',line,flags=re.I)
        line = re.sub(r'^(?:mr|mrs|ms|dr)\.?\s+','',line,flags=re.I)
        if HEADINGS.search(line) or len(line)>60 or not 2<=len(line.split())<=5:
            continue
        if all(ch.isalpha() or ch in " .-'’" for ch in line) and all(any(c.isalpha() for c in part) for part in line.split()):
            return line.title() if line.isupper() or line.islower() else line
    return None

def profile(text):
    text = unicodedata.normalize('NFKC',text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    email = EMAIL.search(text)
    phones=[]
    for line in lines:
        for match in PHONE.finditer(line):
            number=match.group().strip()
            digits=re.sub(r'\D','',number)
            if 10<=len(digits)<=15 and not re.fullmatch(r'\d{4}[-. ]\d{2}[-. ]\d{2}',number):
                phones.append((bool(re.search(r'\b(phone|mob(?:ile)?|tel|contact|whatsapp|cell)\b',line,re.I)),number))
    skills=[(match.start(),skill) for skill,pattern in patterns if (match:=pattern.search(text))]
    return dict(name=find_name(lines),email=email.group() if email else None,
                phone=max(phones,key=lambda x:x[0])[1] if phones else None,
                skills=[name for _,name in sorted(skills)])


def extract(file):
    data = file.read()
    if len(data)>5*1024*1024:
        raise ValueError('Choose a file under 5 MB.')
    suffix = Path(file.filename).suffix.lower()
    if suffix == '.txt':
        return data.decode('utf-8-sig')
    if suffix == '.pdf':
        with pymupdf.open(stream=data, filetype='pdf') as doc:
            if doc.needs_pass or len(doc)>40:
                raise ValueError('Use an unlocked PDF of up to 40 pages.')
            return '\n'.join(page.get_text("text", sort=True) for page in doc)
    if suffix == '.docx':
        with zipfile.ZipFile(BytesIO(data)) as z:
            if z.getinfo('word/document.xml').file_size>12_000_000:
                raise ValueError('Document too large. Paste the text instead.')
            xml=ElementTree.fromstring(z.read('word/document.xml'))
            ns='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
            return '\n'.join(''.join(t.text or '' for t in p.iter(ns+'t')) for p in xml.iter(ns+'p'))
    raise ValueError('Choose a PDF, DOCX or UTF-8 TXT file.')

@app.get('/')
def home():
    try:
        artifacts()
        message = ''
    except RuntimeError as exc:
        message = str(exc)
    except Exception as exc:
        message = f'Unexpected model format ({type(exc).__name__}). Check README.md.'
    return render_template('index.html', setup_error=message)

@app.errorhandler(413)
def oversized(error):
    return jsonify(error='The upload is too large. Choose a file under 5 MB.'),413

@app.post('/predict')
def predict():
    try:
        file=request.files.get('resume')
        text=extract(file) if file else request.form.get('text','')
    except Exception:
        return jsonify(error='Cannot read this file. Try an unlocked PDF, DOCX or UTF-8 TXT under 5 MB.'),400
    if not text.strip():
        return jsonify(error='No readable text found. Paste resume text or use a document with selectable text.'),400
    if len(text)>120000:
        return jsonify(error='Please submit up to 120,000 characters.'),400
    try:
        details=profile(text)
        tf, sc, nb, mapping = artifacts()
        row=tf.transform([clean(text)])
        if row.nnz<3:
            return jsonify(error='Add more details about your tools, projects and experience.'),400
        # All three objects have already been fitted during training.
        x = sc.transform(row.toarray().astype('float32'))
        label = nb.predict(x)[0]
        return jsonify(**details,category=str(mapping[label]),words=len(text.split()))
    except RuntimeError as exc:
        return jsonify(error=str(exc)),503
    except (KeyError, IndexError):
        return jsonify(error='Check the label keys in mapping.pkl.'),503
    except LookupError:
        return jsonify(error='Install the NLTK stopwords and wordnet resources. See README.md.'),503
    except Exception:
        app.logger.exception('Prediction failed')
        return jsonify(error='Prediction failed. See the last error in your Flask terminal.'),503


@app.after_request
def no_cache(response):
    response.headers['Cache-Control']='no-store'
    return response

def prepare(csv_path=None):
    """Train an internally consistent set of artifacts without old text caches."""
    import pandas as pd
    import numpy as np
    from imblearn.over_sampling import SMOTE
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import GaussianNB
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import accuracy_score, f1_score

    if csv_path is None:
        files = [p for folder in (ROOT/'dataset', ROOT) for p in folder.glob('Resumes_8_Categories*.csv')]
        if len(files) != 1:
            raise ValueError('Provide one CSV path, e.g. python app.py --prepare "dataset/Resumes_8_Categories(2).csv"')
        csv_path = files[0]
    df = pd.read_csv(csv_path, dtype='string', encoding='utf-8-sig')
    df.columns = [c.strip().replace('_',' ') for c in df.columns]
    if not {'Category','Resume Content'}.issubset(df.columns):
        raise ValueError('Expected columns Category and Resume Content.')
    labels = {'data analyst':'Data Analyst','cyber security':'Cyber Security',
              'ai engineer':'AI Engineer','data science engineer':'Data Science Engineer',
              'gen ai engineer':'GenAI Engineer','java full stack':'Java Full Stack',
              'python full stack':'Python Full Stack','devops':'DevOps'}
    total = len(df)
    df = df[['Category','Resume Content']].fillna('').apply(lambda c: c.str.strip())
    df = df[(df['Category']!='') & (df['Resume Content']!='')].copy()
    keys = df.Category.str.lower().str.split().str.join(' ')
    if set(keys) != set(labels):
        raise ValueError('Category differences: '+str(set(keys)^set(labels)))
    df['role'] = keys.map(labels)
    df['text'] = df['Resume Content'].map(clean)
    df = df[df.text.str.len()>0]
    print('Rows:',total,'Missing or empty:',total-len(df))
    conflict = df.groupby('text').role.transform('nunique')>1
    rows = df.loc[~conflict].drop_duplicates('text')
    print('Conflicting rows:',int(conflict.sum()),'Redundant copies:',int((~conflict).sum()-len(rows)))
    names = dict(enumerate(labels.values()))
    y = rows.role.map({v:k for k,v in names.items()})
    if y.nunique()!=8 or y.value_counts().min()<8:
        raise ValueError('Too few independent examples in one or more categories for SMOTE.')
    train, test, y_train, y_test = train_test_split(rows.text,y,test_size=.2,random_state=42,stratify=y)
    tf = TfidfVectorizer()
    # Use sparse storage until centering. Cap dense memory by using float32.
    a = tf.fit_transform(train).astype(np.float32)
    b = tf.transform(test).astype(np.float32)
    balanced, target = SMOTE(random_state=42).fit_resample(a,y_train)
    sc = StandardScaler(copy=False)
    features = sc.fit_transform(balanced.toarray())
    model = GaussianNB(var_smoothing=0.022122162910704492).fit(features,target)
    pred = model.predict(sc.transform(b.toarray()))
    print('Train:',len(train),'Test:',len(test),'Vocabulary:',len(tf.vocabulary_))
    print('Correct:',sum(pred==y_test),'Accuracy:',accuracy_score(y_test,pred),'Macro F1:',f1_score(y_test,pred,average='macro'))
    MODELS.mkdir(exist_ok=True)
    for key,value in [('model',model),('scale',sc),('tfidf',tf),('mapping',names)]:
        path = MODELS/(key+'.pkl')
        temp = path.with_suffix('.tmp')
        with temp.open('wb') as f:
            pickle.dump(value,f,protocol=5)
        temp.replace(path)
    artifacts.cache_clear()
    artifacts()
    print('Saved all four files to', MODELS)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',nargs='?',const='',default=None,metavar='CSV')
    args=parser.parse_args()
    if args.prepare is not None:
        prepare(args.prepare or None)
    else:
        app.run(host='127.0.0.1',port=5000,threaded=False)
