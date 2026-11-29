# Échec investigué : réponse vide après un appel d'outil

Trace assainie : [traces/empty_answer_trace.json](traces/empty_answer_trace.json) (expérience `/Shared/arxiv-curator-course`,
run d'évaluation `4dfd9c61…`, agent `0.0.2`, git `85af558`).

## Symptôme
La question « Quel est le principal problème du prospect ? » renvoie `""`. Le juge répond « the answer is empty ».
Même résultat sur 2 des 6 cas du premier run (principal problème, numéro de téléphone).

## Ce que montre la trace
```
call_agent (AGENT)
├─ memory_load        RETRIEVER
├─ llm_call           content="" , tool_calls=[search_calls]        ← OK
├─ search_calls       TOOL  (3,7 s)
├─ llm_call           content="" , tool_calls=null                  ← le problème
│     reasoning_content: "Les résultats ne parlent pas du problème… Let's search more broadly.{ "query": "pain du pros…"
└─ memory_save        CHAIN  (sauvegarde la réponse vide)
```
Au 2e tour de boucle, le modèle (gpt-oss via la gateway) **écrit l'appel d'outil suivant en texte dans son raisonnement**
au lieu de produire un vrai `tool_calls`. Le message a donc `content=""` et pas de `tool_calls`.

## Cause racine
`CallAgent.chat` traitait « pas de `tool_calls` » comme « réponse finale ». Un message vide terminait donc le tour,
était renvoyé à l'utilisateur **et** sauvegardé dans Lakebase (l'historique de la session contenait ensuite une réponse
vide). Rien dans le code ne distinguait « réponse » de « message vide ».

## Correctif ([agent.py](../src/arxiv_curator/agent.py))
- Un message vide sans outil n'est plus final : l'agent relance le modèle avec une consigne (`EMPTY_ANSWER_NUDGE`),
  dans la limite de `max_steps`, et marque la trace `empty_llm_message=true` (filtrable dans l'UI).
- Si aucune réponse n'est obtenue, l'agent renvoie un message d'échec explicite, tag `outcome=step_limit`, et **ne
  sauvegarde pas** le tour en mémoire.
- Le prompt exige de toujours conclure par une réponse écrite.

## Cas de régression
- `tests/test_agent_regression.py` (hors ligne, LLM simulé) : message vide après outil → relancé ; tour échoué → non sauvegardé.
- `data/eval_dataset.jsonl`, cas `regression_empty_answer`, et scorer `non_empty_answer` dans `evaluation.py`.

## Résultat
Réponses vides : 2/6 dans le run initial → 0/7 après correctif (`non_empty_answer` = 1.0). Voir le tableau des runs dans la PR.
