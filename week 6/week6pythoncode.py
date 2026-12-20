import random import
matplotlib.pyplot as plt
# Gene Expression Algorithm (compact gene-expression
search) # Chromosomes encode coefficients of a polynomial
expression: # f(x) = a*x*x + b*x + c random.seed(42)
POPULATION_SIZE = 60
GENERATIONS = 120
MUTATION_RATE = 0.12
TARGET = lambda x: x*x + 2*x + 1
SAMPLES = [-3, -2, -1, 0, 1, 2, 3]
def expression(chromosome,
x): a, b, c = chromosome
return a*x*x + b*x + c
def fitness(chromosome):
 error = sum( (expression(chromosome,
x) - TARGET(x))**2 for x in SAMPLES
) return 1 / (1 + error)
def create_gene(): return [random.uniform(-3,
3) for _ in range(3)]
def crossover(parent1, parent2): point
= random.randint(1, 2) return
parent1[:point] + parent2[point:]
def mutate(chromosome): child =
chromosome[:] for i in range(3): if
random.random() < MUTATION_RATE:
child[i] += random.uniform(-0.5, 0.5)
return child
population = [create_gene() for _ in range(POPULATION_SIZE)]
history = []
for generation in range(GENERATIONS):
 population.sort(key=fitness, reverse=True)
next_population = population[:2] # elitism
 while len(next_population) < POPULATION_SIZE:
p1, p2 = random.sample(population[:20], 2)
child = mutate(crossover(p1, p2))
next_population.append(child)
 population = next_population
history.append(fitness(population[0]))
best = max(population, key=fitness)
print("GENE EXPRESSION ALGORITHM") print("--
-----------------------")
print("Best expression: {:.4f}x^2 + {:.4f}x +
{:.4f}".format(*best)) print("Target expression: x^2 + 2x + 1")
print("Fitness:", round(fitness(best), 6)) print("Generations:",
GENERATIONS)
plt.plot(history) plt.title("GEA
Fitness Convergence")
plt.xlabel("Generation")
plt.ylabel("Fitness")
plt.grid(True)
plt.savefig("gea_convergence.png", dpi=160)
plt.show()
