
# SpendSense – AI Financial Intelligence

SpendSense is an AI-powered personal finance management platform designed to help individuals track expenses, analyse spending patterns, manage budgets and improve saving habits.

## Core Features

### Financial Dashboard
- Income and expenditure summaries
- Available monthly balance
- Cash-flow visualisation
- Spending category analysis
- Savings progress
- Upcoming payments

### Smart Expense Management
- Manual transaction entry
- Automatic expense categorisation
- CSV transaction imports
- Excel financial record imports
- PDF statement extraction
- Receipt image OCR
- Duplicate transaction detection
- Transaction verification

### Financial Intelligence
- Monthly expense forecasting
- Budget overspending warnings
- Spending pattern analysis
- Personalised financial recommendations

### RAG Financial Assistant
- Financial knowledge retrieval
- TF-IDF document retrieval
- Relevant knowledge passages
- Groq-powered response generation
- Source identification

### Financial Planning
- Category-wise budgets
- Savings goals
- Bills and payments
- Financial reports
- CSV exports

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Streamlit | Frontend and deployment |
| Groq API | AI language model |
| SQLite | Financial database |
| Pandas | Financial data analysis |
| Plotly | Interactive visualisations |
| PyMuPDF | PDF extraction |
| Tesseract OCR | Receipt recognition |
| Scikit-learn | RAG retrieval |
| GitHub | Source code management |

## Installation

Install Python dependencies:

pip install -r requirements.txt

Install Tesseract OCR on your computer.

Run:

streamlit run app.py

## Groq API Configuration

Create a Groq API key:

https://console.groq.com/keys

For local testing, create:

.streamlit/secrets.toml

Add:

GROQ_API_KEY = "your_api_key"

Never commit this file to GitHub.

## RAG Knowledge Base

Financial educational documents are stored in:

knowledge_base/financial_knowledge.txt

The RAG engine uses TF-IDF retrieval and cosine similarity to retrieve relevant passages.

Groq generates answers using the retrieved information and the user's financial summary.

## Deployment

Deploy through Streamlit Community Cloud:

https://share.streamlit.io/

Connect your GitHub repository and select app.py.

Configure GROQ_API_KEY under Streamlit Secrets.

## Limitations

- No direct bank integration.
- No multi-user authentication.
- Local SQLite storage is used.
- OCR and AI extraction require human verification.
- Forecasts are estimates, not guaranteed predictions.
- RAG retrieves from the supplied financial knowledge base.

## Project

SpendSense – AI Financial Intelligence

Hackathon Prototype.
