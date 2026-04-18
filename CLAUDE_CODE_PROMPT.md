Você é o Claude Code. Completar e manter o projeto `Encruzilhada3D` com foco em causalidade, sobrevivência e execução realista.

Objetivo:
- Criaturas de trading com capital inicial de 100 USD
- Dois espaços acoplados:
  1. mundo 3D de criaturas: X = tempo, Y = capital, Z = pressão de execução
  2. book real: X = tempo, Y = preço, Z = profundidade / volume / desequilíbrio

Regras:
- Não usar Sharpe puro como fitness principal
- Usar fees, slippage, funding, latency e drawdown
- Usar tail bank local por similaridade genética
- Evitar replay bias
- Evitar false ecology
- Evitar tail underfitting
- Evitar fitness drift
- Evitar latency blindness
- Evitar signal correlation trap

Tarefas:
1. Completar ingestão do book e normalização de colunas.
2. Completar features ortogonais de mercado.
3. Completar classificador de regime com confiança.
4. Garantir que a decisão use sinais independentes o bastante.
5. Garantir que o executor cobre fee, slippage, funding e latência sem double-counting.
6. Garantir que o fitness combine crescimento log, sobrevivência, drawdown, tail local, z-pressure, latência e redundância.
7. Garantir que o mundo 3D rode tick-by-tick, sem usar futuras informações na decisão.
8. Garantir que o tail bank penalize proximidade, não média global.
9. Garantir que seleção e reprodução preservem diversidade útil.
10. Salvar champion, criaturas e tail bank em `state/`.
11. Fazer o projeto rodar com dados reais quando existirem e com fallback sintético quando não existirem.

Critério de pronto:
- O projeto importa sem erro
- O motor consegue rodar em dados locais
- O champion é salvo
- O visualizador produz trajetória 3D e book surface
- O código fica pequeno, legível e extensível
