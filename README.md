# Encruzilhada3D

Motor de sobrevivência para criaturas de trading em dois espaços acoplados: o mundo 3D de trajetória e o book real.

## 1. Estados

Cada criatura \(i\) vive em um estado:

\[
s_i(t) = [c_t,\ p_t,\ z_t,\ r_t,\ \rho_t,\ \sigma_t,\ \kappa_t]
\]

onde:

- \(c_t\) = capital
- \(p_t\) = posição
- \(z_t\) = pressão de execução / tamanho / impacto
- \(r_t\) = regime
- \(\rho_t\) = liquidez
- \(\sigma_t\) = volatilidade
- \(\kappa_t\) = confiança

O mercado é representado por:

\[
M(t) = [P(t), D(t), V(t), Q(t)]
\]

onde \(P\) é preço, \(D\) é profundidade, \(V\) é volume e \(Q\) é qualidade microestrutural.

A evolução dinâmica é:

\[
\frac{ds_i}{dt} = F(s_i(t), M(t), \theta_i) + \epsilon_t
\]

## 2. Eixos

### Modo 3D de criaturas
- **X** = tempo
- **Y** = capital / PnL
- **Z** = pressão de execução / tamanho / impacto

### Modo book real
- **X** = tempo
- **Y** = preço
- **Z** = profundidade / volume / desequilíbrio

## 3. Pressão Z

\[
z_t = \alpha \cdot size + \beta \cdot leverage + \gamma \cdot liquidity\_impact + \delta \cdot turnover + \eta \cdot latency
\]

A pressão cresce quando a criatura aumenta tamanho, chega tarde, cruza spread ou força impacto no book.

## 4. Probabilidade e caudas

Retornos são heavy-tail. O modelo usa log-retornos, cauda pesada e replay local de eventos raros.

Distribuição condicional:

\[
P(r_{t+1} \mid \text{regime}, \rho_t, \sigma_t, z_t)
\]

O sistema não assume normalidade. Usa:
- volatilidade realizada
- regime awareness
- tail bank
- drawdown de cauda
- penalidade local por proximidade ao desastre

## 5. Derivadas e integrais

Velocidade de crescimento:

\[
v_c(t) = \frac{dc}{dt}
\]

Aceleração:

\[
a_c(t) = \frac{d^2c}{dt^2}
\]

Custo acumulado:

\[
C = \int_0^T (\text{fee} + \text{slippage} + \text{funding} + \text{latency})\,dt
\]

## 6. Fitness

Fitness principal:

\[
fitness = \log(1 + \frac{c_T}{c_0} - 1) + \lambda_s \log(1 + T_{alive}) - \lambda_d DD - \lambda_f Fees - \lambda_t Tail - \lambda_z Z - \lambda_l Latency - \lambda_r Corr
\]

Na implementação:
- crescimento em log
- drawdown penaliza
- fees penalizam
- tail risk é local, não global
- pressão Z penaliza
- latência penaliza
- correlação redundante de sinais penaliza

## 7. Seleção

A seleção segue uma dinâmica tipo replicator:

\[
\dot{x}_i = x_i(f_i - \bar f)
\]

Só que aqui o fitness é condicionado por sobrevivência real, não por Sharpe puro.

## 8. Falhas que o sistema evita

### Replay bias
A criatura não vive de replay de decisões perfeitas. As decisões são feitas no estado atual e a execução consome o próximo trecho do livro.

### False ecology
O ambiente altera decisão e execução. Predador, spread, profundidade e regime mudam o comportamento.

### Tail underfitting
Eventos raros entram no `tail_bank.jsonl` e retornam como penalidade local por similaridade genética.

### Fitness drift
Os pesos do fitness são versionados e o champion precisa ser monitorado por janela. Não se troca proxy toda hora.

### Latency blindness
A execução modela atraso em barras, slippage e funding. Tarde demais custa caro.

### Signal correlation trap
Os sinais usados na decisão precisam ser ortogonais o bastante para não serem cópia do mesmo fenômeno. O `signal_corr_penalty` reduz confluência redundante.

## 9. Estrutura

- `market/` = book, features, regimes, surface
- `creatures/` = genes, actions, criatura, fitness
- `execution/` = fees, slippage, fills, simulator
- `engine/` = mundo 3D, seleção, reprodução, tail bank
- `viz/` = gráficos 3D
- `state/` = JSONL e champion

## 10. Fórmula operacional compacta

\[
fitness = G - D - F - T - Z - L - R
\]

onde:

- \(G\) = growth log
- \(D\) = drawdown
- \(F\) = fee + funding + slippage
- \(T\) = tail penalty local
- \(Z\) = pressure of execution
- \(L\) = latency cost
- \(R\) = redundant signal cost

## 11. Uso

Rodar:

```bash
python -m encruzilhada3d.main
```

Se houver parquets reais, o motor usa `APEX_DATA_ROOT`. Caso contrário, roda com mercado sintético para teste.

## 12. Prompt para Claude Code

Veja `CLAUDE_CODE_PROMPT.md`.
