# 🤖 Machine Learning Model Automation | Automação de Modelos de Machine Learning

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)
![Lint](https://img.shields.io/badge/Lint-pylint-yellow)
![Formatter](https://img.shields.io/badge/Formatter-black-black)
![Tests](https://img.shields.io/badge/Tests-pytest-green)
![Coverage](https://img.shields.io/badge/Coverage-86%25-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 🇺🇸 English

### Overview
This project automates the complete **Machine Learning pipeline** — from data loading and preprocessing to model training, evaluation, and report generation (Excel, HTML, and PDF).

---

### 🧠 Key Features

- **Automated ML Pipeline** — loads data, detects target column, and trains multiple models.  
- **Multi-model Evaluation** — compares classical, ensemble, and neural models (Scikit-learn, XGBoost, LightGBM).  
- **Dynamic Reporting** — generates rich reports:  
  - 📊 Excel summary (`model_results.xlsx`)  
  - 🌐 HTML comparison chart (`model_comparison.html`)  
  - 🧾 PDF report (`model_report.pdf`)  
- **Structured Logging** — asynchronous JSON-based logging powered by the `pylogcfg` module.

---

### ⚙️ Technologies

| Category | Libraries |
|-----------|------------|
| **Core ML** | scikit-learn, XGBoost, LightGBM |
| **Visualization** | Plotly |
| **Reporting** | Borb (PDF), XlsxWriter |
| **Logging** | Custom async JSON logger (`pylogcfg`) |
| **Utilities** | Pandas, NumPy, Pathlib |

---

### 📂 Project Structure

src/
├── automl/
│   ├── data_loader.py          → Loads and validates datasets  
│   ├── data_analyzer.py        → Performs EDA and correlations  
│   ├── model_trainer.py        → Trains and evaluates models  
│   ├── report_generator.py     → Creates Excel/HTML reports  
│   ├── report_pdf_generator.py → Creates PDF reports  
│   └── ml_automation.py        → Main ML pipeline orchestration  
│
└── pylogcfg/
    ├── cfg_pylogcfg.py         → Logging configuration module  
    └── pylogcfg.py             → Async structured logger  

---

### 🚀 How to Run

1. **Create a virtual environment**
   ```bash
   python -m venv .venv
   ```

2. **Activate it**
   ```bash
   # Windows
   .venv\Scripts\activate
   # Linux/macOS
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the pipeline**
   ```bash
   python src/main.py
   ```

---

### 🧪 Testing

Run all unit tests:
```bash
pytest -v
```

✅ All 30 automated tests passed successfully with 86% coverage.

---

### 📊 Output Example

| File | Description |
|------|--------------|
| `data/output/model_results.xlsx` | Model metrics (Accuracy, F1, Precision, etc.) |
| `data/output/model_comparison.html` | Interactive accuracy comparison chart |
| `data/output/model_report.pdf` | Final summary report with charts |

---

### 🧑‍💻 Author

**Tácio Rafael Dewes**  
📧 [taciodewes@gmail.com](mailto:taciodewes@gmail.com)  
🔗 [LinkedIn](https://www.linkedin.com/in/taciodewes)

---

### 🪪 License

This project is licensed under the **MIT License** — see `license.txt` for details.

---

## 🇧🇷 Português

### Visão Geral
Este projeto automatiza todo o **pipeline de Machine Learning** — desde o carregamento e pré-processamento dos dados até o treinamento, avaliação e geração de relatórios (Excel, HTML e PDF).

---

### 🧠 Principais Funcionalidades

- **Pipeline de ML Automatizado** — carrega dados, detecta a coluna alvo e treina múltiplos modelos.  
- **Avaliação Multi-modelo** — compara modelos clássicos, de ensemble e neurais (Scikit-learn, XGBoost, LightGBM).  
- **Relatórios Dinâmicos** — gera relatórios completos:  
  - 📊 Resumo em Excel (`model_results.xlsx`)  
  - 🌐 Gráfico comparativo em HTML (`model_comparison.html`)  
  - 🧾 Relatório em PDF (`model_report.pdf`)  
- **Logging Estruturado** — logs assíncronos em JSON com suporte ao módulo `pylogcfg`.

---

### ⚙️ Tecnologias

| Categoria | Bibliotecas |
|------------|-------------|
| **Core ML** | scikit-learn, XGBoost, LightGBM |
| **Visualização** | Plotly |
| **Relatórios** | Borb (PDF), XlsxWriter |
| **Logging** | Logger assíncrono customizado (`pylogcfg`) |
| **Utilitários** | Pandas, NumPy, Pathlib |

---

### 📂 Estrutura do Projeto

src/
├── automl/
│   ├── data_loader.py          → Carrega e valida datasets  
│   ├── data_analyzer.py        → Realiza EDA e correlações  
│   ├── model_trainer.py        → Treina e avalia modelos  
│   ├── report_generator.py     → Gera relatórios Excel/HTML  
│   ├── report_pdf_generator.py → Gera relatórios em PDF  
│   └── ml_automation.py        → Orquestração principal do pipeline  
│
└── pylogcfg/
    ├── cfg_pylogcfg.py         → Módulo de configuração de logging  
    └── pylogcfg.py             → Logger estruturado assíncrono  

---

### 🚀 Como Executar

1. **Crie um ambiente virtual**
   ```bash
   python -m venv .venv
   ```

2. **Ative o ambiente**
   ```bash
   # Windows
   .venv\Scripts\activate
   # Linux/macOS
   source .venv/bin/activate
   ```

3. **Instale as dependências**
   ```bash
   pip install -r requirements.txt
   ```

4. **Execute o pipeline**
   ```bash
   python src/main.py
   ```

---

### 🧪 Testes

Execute todos os testes unitários:
```bash
pytest -v
```

✅ Todos os 30 testes automatizados passaram com sucesso (86% de cobertura).

---

### 📊 Exemplos de Saída

| Arquivo | Descrição |
|----------|------------|
| `data/output/model_results.xlsx` | Métricas dos modelos (Acurácia, F1, Precisão, etc.) |
| `data/output/model_comparison.html` | Gráfico interativo de comparação de acurácia |
| `data/output/model_report.pdf` | Relatório final com gráficos e métricas |

---

### 🧑‍💻 Autor

**Tácio Rafael Dewes**  
📧 [taciodewes@gmail.com](mailto:taciodewes@gmail.com)  
🔗 [LinkedIn](https://www.linkedin.com/in/taciodewes)

---

### 🪪 Licença

Este projeto é licenciado sob a **MIT License** — consulte `license.txt` para mais detalhes.