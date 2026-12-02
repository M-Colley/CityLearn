# Fornecedores externos de mobilidade

Um fornecedor de mobilidade permite que um simulador como o SUMO decida onde e quando estacionam os veículos elétricos (VE). O CityLearn calcula a energia de carga e descarga de cada intervalo. O fornecedor pode usar a energia e o estado de carga (SOC) resultantes na decisão seguinte sobre o percurso ou o estacionamento.

[English version](../mobility_provider.md)

## Configuração

Por omissão, o CityLearn lê o ficheiro de horários do carregador. Numa topologia estática, defina `"charger_simulation": {"source": "external"}` em cada carregador controlado pelo fornecedor. Atribua um identificador único a cada carregador e um nome em `electric_vehicles_def` a cada veículo. Defina `"external": true` nos veículos cujo SOC de condução é controlado pelo fornecedor. O CityLearn aplica o carregamento e as perdas em repouso a esses veículos e omite a variação aleatória do SOC de condução.

Atribua o objeto de integração a `env.mobility_provider` antes de chamar `env.reset()`. Passar `mobility_provider` ao construtor de `CityLearnEnv` também chama o fornecedor durante a reinicialização do construtor.

## Passo de controlo

| Método | Quando é chamado |
|---|---|
| `reset(env)` | Depois de o CityLearn reiniciar os edifícios e os VE e antes de associar os carregadores no passo 0. |
| `update(env, time_step)` | Depois de o CityLearn calcular a energia do intervalo anterior e antes de associar os carregadores e gerar as observações do novo intervalo. |
| `finalize(env)` | Opcional. Lê a energia e o SOC do último intervalo após a transição terminal. |

Os dois primeiros métodos podem escrever através de `env.mobility`. O método terminal tem acesso de leitura. `step_many()` segue o mesmo ciclo que os passos individuais.

## Estado do carregador e resultados

| Método | Efeito |
|---|---|
| `connect(charger_id, ev_id, ...)` | Liga um veículo a um carregador. |
| `incoming(charger_id, ev_id, arrival_steps=..., soc_on_arrival=...)` | Indica uma chegada prevista. Se o VE estava ligado ao carregador, a sessão termina. |
| `away(charger_id)` | Liberta o carregador. Use-o antes de ligar o seu VE a outro carregador. |
| `set_vehicle_soc(ev_id, soc)` | Define o SOC de um veículo entre sessões de carregamento. |
| `vehicle_soc(ev_id)` | Lê o SOC da bateria no início do passo como uma fração entre 0 e 1. |
| `charger_energy_kwh(charger_id)` | Lê a energia CA com sinal do último intervalo terminado. Valores positivos correspondem a carregamento. |
| `charger_power_kw(charger_id)` | Lê a potência CA média durante o último intervalo terminado do CityLearn. |

Uma ligação mantém-se até que o fornecedor a liberte ou substitua. As contagens até à chegada e à partida diminuem até zero. O fornecedor controla quando o veículo se desliga. As propriedades `external_charger_ids`, `external_vehicle_ids` e `vehicle_ids` enumeram os identificadores conhecidos.

No início de uma sessão, `connect(..., soc=...)` pode indicar o SOC de chegada. Se este for omitido, o CityLearn usa o SOC atual do veículo. `departure_steps` e `required_soc` definem a previsão de partida e o SOC pretendido. O argumento opcional `session_id` distingue sessões consecutivas no mesmo veículo e carregador. `connected_seconds` define a duração da transferência de potência no intervalo atual. `discharge_soc_floor` define o limite de descarga da sessão. Se o serviço elétrico limitar a potência do carregador, utiliza a potência durante a ligação. A oferta e a procura durante uma falha de energia consideram a energia transferida durante essa ligação. O fornecedor lê a potência média do intervalo de controlo completo.

O controlador recebe as observações habituais dos carregadores após a associação. Na interface de entidades, o SOC de um veículo é visível enquanto está ligado. O fornecedor pode ler o SOC de um veículo afastado.

## Avaliação

A referência business-as-usual do CityLearn repete as ligações observadas e aplica as variações de SOC registadas pelo fornecedor ao seu próprio histórico de carga. Esta comparação fixa a mobilidade observada. Para avaliar como outra política de carregamento afeta os percursos ou o estacionamento, execute um episódio separado em tempo real no SUMO com essa política.

## Exemplo

```python
class Provider:
    def reset(self, env):
        env.mobility.connect("charger_1_1", "EV_1", soc=0.4, departure_steps=2)

    def update(self, env, time_step):
        if time_step == 2:
            env.mobility.away("charger_1_1")
            soc = env.mobility.vehicle_soc("EV_1")
            env.mobility.set_vehicle_soc("EV_1", max(0.0, soc - 0.1))
        elif time_step == 3:
            env.mobility.connect("charger_2_1", "EV_1", connected_seconds=450)


env.mobility_provider = Provider()
observations, info = env.reset()
```

O exemplo assume um intervalo de controlo de 900 segundos e dois carregadores externos. O [adaptador de referência para SUMO](https://github.com/M-Colley/mobility-energy-cosim) implementa o ciclo de vida do fornecedor com um simulador externo.
