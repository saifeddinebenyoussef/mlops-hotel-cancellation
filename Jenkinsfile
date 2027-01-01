// Jenkinsfile : le pipeline est décrit dans un fichier versionné
pipeline {
    agent any

    options {
        timestamps()
        disableConcurrentBuilds()
    }

    environment {
        IMAGE = 'ghcr.io/saifeddinebenyoussef/mlops-hotel-cancellation'
    }

    stages {
        stage('Installer') {
            steps {
                sh 'python3 -m venv venv'
                sh 'venv/bin/pip install -r requirements-dev.txt'
            }
        }
        stage('Entrainer') {
            steps {
                sh 'venv/bin/python ci/entrainer_ci.py'
            }
        }
        stage('Tests') {
            steps {
                sh 'venv/bin/pytest tests -v --junitxml=rapport.xml'
            }
            post {
                always {
                    junit 'rapport.xml'
                }
            }
        }
        stage('Image Docker') {
            steps {
                sh 'docker build -f docker/Dockerfile -t hotel-api:$BUILD_NUMBER .'
            }
        }
        stage('Publier sur GHCR') {
            when { branch 'develop' }
            steps {
                // Identifiant "github-pat" enregistré dans Jenkins, jamais ici.
                withCredentials([usernamePassword(credentialsId: 'github-pat',
                        usernameVariable: 'GH_USER',
                        passwordVariable: 'GH_TOKEN')]) {
                    sh '''
                        echo "$GH_TOKEN" | docker login ghcr.io -u "$GH_USER" --password-stdin
                        docker tag hotel-api:$BUILD_NUMBER $IMAGE:jenkins-$BUILD_NUMBER
                        docker push $IMAGE:jenkins-$BUILD_NUMBER
                    '''
                }
            }
            post {
                always {
                    sh 'docker logout ghcr.io'
                }
            }
        }
    }

    post {
        success { echo 'Pipeline terminé avec succès' }
        failure { echo "Pipeline en échec : ouvrez le journal de l'étape en rouge" }
    }
}
