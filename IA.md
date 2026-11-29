# Utilisation de l'IA — TP4 RAG

**Étudiant :** Mohamed Yawina  
**Outil :** ChatGPT  
**Partie :** Tests Java

## 1. RAG naïf et configuration du projet

- **Problème rencontré :** comprendre les étapes du RAG et configurer les dépendances Maven. Certaines corrections du professeur étaient inaccessibles (erreur 403).
- **Raison de l'utilisation :** comprendre les consignes et obtenir une aide technique pour avancer.
- **Prompt (résumé, non verbatim) :** demander un accompagnement étape par étape pour réaliser le TP4.
- **Réponse (résumé) :** proposition d'une configuration Maven et d'exemples Java pour charger le PDF, découper le document, calculer les embeddings et les stocker.
- **Ce que j'ai appris :** le RAG comporte une phase d'indexation et une phase de recherche. Les embeddings permettent de retrouver les segments proches de la question.

## 2. Logging et transformation des requêtes

- **Problème rencontré :** une question de suivi ne permettait pas de retrouver des extraits suffisamment pertinents.
- **Raison de l'utilisation :** comprendre les logs et le rôle de l'historique.
- **Prompt (résumé, non verbatim) :** demander une aide pour analyser les résultats et intégrer la transformation de requête.
- **Réponse (résumé) :** utiliser CompressingQueryTransformer avec DefaultRetrievalAugmentor et comparer les logs avant et après la modification.
- **Ce que j'ai appris :** la reformulation précise le sujet de la question à partir de l'historique. Elle améliore la recherche, mais ne garantit pas une réponse exacte.

## 3. Routage et RAG conditionnel

- **Problème rencontré :** choisir la bonne source et éviter une recherche documentaire pour une simple salutation.
- **Raison de l'utilisation :** comprendre le fonctionnement de QueryRouter et son intégration.
- **Prompt (résumé, non verbatim) :** demander un accompagnement pour les tests de routage et de RAG conditionnel.
- **Réponse (résumé) :** utiliser LanguageModelQueryRouter pour sélectionner les sources et un QueryRouter personnalisé pour retourner une liste vide lorsque le RAG n'est pas nécessaire. Des exemples de code ont été proposés.
- **Ce que j'ai appris :** le routeur choisit les retrievers. Une liste vide permet de répondre sans récupération documentaire.

## 4. Documentation de l'utilisation de l'IA

- **Problème rencontré :** vérifier si mon fichier IA.md respecte les consignes du professeur.
- **Raison de l'utilisation :** comprendre les informations obligatoires à fournir.
- **Prompt utilisé (exact) :** « cette version respecte les consignes du prof ? »
- **Réponse de ChatGPT (extrait exact) :** « La dernière version est trop générale et ne respecte pas toutes ses consignes. »
- **Ce que j'ai appris :** il faut indiquer les difficultés, les raisons, les prompts, les réponses et les acquis pour chaque utilisation de l'IA.

## Bilan

J'ai utilisé les supports du professeur et une assistance de ChatGPT pour comprendre les notions, obtenir des exemples, et analyser les résultats. J'ai exécuté les tests et les compilations dans mon environnement de développement.

