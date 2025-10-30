pipeline {
  agent any

  environment {
    MLFLOW_TRACKING_URI = 'mlruns'
    PIP_DISABLE_PIP_VERSION_CHECK = '1'
    PYTHONUNBUFFERED = '1'
  }

  options { timestamps() }

  stages {
    stage('Checkout') {
      steps { checkout scm }
    }

    stage('Setup Python') {
      steps {
        bat '''
          python --version || py -3 --version
          python -m pip install --upgrade pip
          pip install -r requirements.txt
        '''
      }
    }

    stage('Build RAG Index') {
      steps {
        bat 'python src\\rag_build_index.py'
      }
    }

    stage('Unit Tests') {
      steps {
        bat '''
          pip install pytest
          mkdir reports 2>nul
          pytest -q --junitxml=reports\\pytest.xml
        '''
      }
      post {
        always {
          junit allowEmptyResults: true, testResults: 'reports/pytest.xml'
        }
      }
    }

    stage('Evaluate & Log to MLflow') {
      steps {
        bat 'python src\\eval_qa.py'
      }
    }

    stage('Archive Artifacts') {
      steps {
        archiveArtifacts artifacts: 'artifacts/**,data/**,mlruns/**', fingerprint: true
      }
    }
  }

  post {
    success { echo '✅ Pipeline OK — MLflow runları mlruns/ altında.' }
    always  { echo 'Done.' }
  }
}
