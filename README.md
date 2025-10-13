# Ollama Code-Assistant

Ce dépôt contient un script Python qui transforme un modèle Ollama en assistant de développement capable d'inspecter, modifier et exécuter des fichiers avec confirmation humaine. L'outil est pensé pour analyser rapidement un projet local, générer un prompt structuré et ouvrir une boucle de discussion interactive avec le modèle.

## Fonctionnalités principales
- 📁 Exploration récursive d'un répertoire et sélection automatique des fichiers texte pertinents.
- 📦 Limitation configurable de la taille maximale par fichier et du volume total envoyé au modèle.
- 🤖 Prompt riche décrivant les règles d'utilisation des outils disponibles (lecture, écriture et exécution de code).
- 🧠 Boucle de chat interactive avec streaming, suivi du raisonnement et gestion des appels d'outils du modèle.
- 🛡️ Garde-fous lors de l'écriture et de l'exécution de fichiers : aperçu du contenu, confirmations explicites et détection de motifs dangereux.

## Prérequis
- Python 3.9 ou supérieur.
- [Ollama](https://ollama.com/download) installé et un modèle compatible (par défaut `gpt-oss:20b`).
- Dépendances Python :
  - `ollama`
  - `tqdm`
  - `rich`

Installez les dépendances avec :

```bash
pip install -r requirements.txt  # si vous maintenez un fichier de dépendances
```

ou directement :

```bash
pip install ollama tqdm rich
```

Assurez-vous également que le modèle souhaité est disponible localement :

```bash
ollama pull gpt-oss:20b
ollama serve
```

## Utilisation
Lancez l'assistant sur le répertoire de votre choix :

```bash
python3 analyse_fichiers_llm.py /chemin/vers/mon/projet
```

Paramètres disponibles :

| Option | Description |
| ------ | ----------- |
| `directory` | Chemin du répertoire à analyser (par défaut `.`). |
| `-v`, `--verbose` | Active les journaux détaillés (utile pour le débogage). |
| `-r`, `--reasoning {low,medium,high}` | Ajuste la profondeur de réflexion demandée au modèle (par défaut `medium`). |
| `-t`, `--exec-timeout` | Timeout en secondes pour l'exécution de scripts Python (défaut : `30`). |
| `--max-retries` | Nombre maximum de tentatives d'exécution pour un même fichier (défaut : `3`). |

Au démarrage, le script collecte les fichiers, construit le prompt et ouvre une session interactive :
1. Posez vos questions ou donnez des instructions dans le terminal.
2. Si le modèle souhaite lire, écrire ou exécuter un fichier, vous verrez une demande détaillée et devrez confirmer ou refuser.
3. Les résultats (contenu de fichiers, sorties d'exécution, etc.) sont renvoyés au modèle et affichés dans le terminal.

## Bonnes pratiques
- Lancez l'assistant dans un environnement isolé ou sur un clone du dépôt si vous craignez des modifications non désirées.
- Utilisez le mode verbeux (`-v`) pour suivre finement les échanges entre le modèle, les outils et le script.
- Paramétrez `MAX_TOTAL_BYTES` et `MAX_BYTES_PER_FILE` dans le script si vos projets dépassent les limites par défaut.

## Dépannage
- **Le modèle ne répond pas** : vérifiez que `ollama serve` est actif et que le modèle spécifié existe localement.
- **Erreur de connexion** : assurez-vous que l'API Ollama est accessible (port 11434 par défaut) et qu'aucun proxy ne bloque la requête.
- **Problèmes d'encodage** : le script lit les fichiers en UTF-8. Pour d'autres encodages, adaptez la fonction `read_file`.

## Licence
Aucune licence explicite n'est fournie. Vérifiez auprès de l'auteur avant toute redistribution.
