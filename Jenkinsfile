// Partie 6 : équivalent Jenkins. L'agent n'a besoin que de Git et Docker.
pipeline {
    agent any

    triggers {
        githubPush()   // déclenché par le webhook GitHub
    }

    environment {
        IMAGE = 'ghcr.io/saifeddinebenyoussef/mlops-hotel-cancellation'
    }

    stages {
        stage('Installation, entraînement, tests') {
            steps {
                // Le code est envoyé dans un conteneur Python jetable.
                sh '''
                    tar --exclude=.git --exclude=venv -cf - . |
                    docker run --rm -i -w /work python:3.11-slim sh -c "
                        tar -xf - &&
                        pip install -q -r requirements-dev.txt &&
                        python ci/entrainer_ci.py &&
                        pytest tests -v"
                '''
            }
        }
        stage("Construction de l'image") {
            steps {
                sh 'docker build -f docker/Dockerfile -t $IMAGE:jenkins .'
            }
        }
        stage('Publication sur GHCR') {
            when {
                expression {
                    env.BRANCH_NAME == 'develop' || env.GIT_BRANCH == 'origin/develop'
                }
            }
            steps {
                // Identifiant "ghcr" créé dans Jenkins : jamais dans ce fichier.
                withCredentials([usernamePassword(credentialsId: 'ghcr',
                        usernameVariable: 'GHCR_USER',
                        passwordVariable: 'GHCR_TOKEN')]) {
                    sh '''
                        echo "$GHCR_TOKEN" | docker login ghcr.io -u "$GHCR_USER" --password-stdin
                        docker push $IMAGE:jenkins
                        docker logout ghcr.io
                    '''
                }
            }
        }
    }
}
