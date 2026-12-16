"""Benchmark de 40 tareas de programación Python en español para entrenamiento y evaluación GRPO."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class CodingTask:
    name: str
    difficulty: int
    prompt: str
    tests: Tuple[str, ...]
    reference_solution: str


GRPO_TASKS: Tuple[CodingTask, ...] = (
    # =========================================================================
    # Tier 1: Básico (10 tareas)
    # =========================================================================
    CodingTask(
        name="sumar",
        difficulty=1,
        prompt="Escribí una función en Python llamada sumar(a, b) que devuelva la suma de a y b.",
        tests=(
            "assert sumar(2, 3) == 5",
            "assert sumar(-1, 4) == 3",
            "assert sumar(0, 0) == 0",
            "assert sumar(-5, -7) == -12",
        ),
        reference_solution=(
            "def sumar(a, b):\n"
            "    return a + b"
        ),
    ),
    CodingTask(
        name="es_par",
        difficulty=1,
        prompt="Escribí una función en Python llamada es_par(n) que devuelva True si n es par y False si es impar.",
        tests=(
            "assert es_par(4) is True",
            "assert es_par(7) is False",
            "assert es_par(0) is True",
            "assert es_par(-6) is True",
        ),
        reference_solution=(
            "def es_par(n):\n"
            "    return n % 2 == 0"
        ),
    ),
    CodingTask(
        name="area_rectangulo",
        difficulty=1,
        prompt="Escribí una función en Python llamada area_rectangulo(base, altura) que devuelva el área de un rectángulo.",
        tests=(
            "assert area_rectangulo(5, 3) == 15",
            "assert area_rectangulo(10, 0) == 0",
            "assert area_rectangulo(2.5, 4) == 10.0",
            "assert area_rectangulo(7, 7) == 49",
        ),
        reference_solution=(
            "def area_rectangulo(base, altura):\n"
            "    return base * altura"
        ),
    ),
    CodingTask(
        name="mayor_de_dos",
        difficulty=1,
        prompt="Escribí una función en Python llamada mayor_de_dos(a, b) que devuelva el mayor de los dos números.",
        tests=(
            "assert mayor_de_dos(10, 3) == 10",
            "assert mayor_de_dos(-5, -2) == -2",
            "assert mayor_de_dos(4, 4) == 4",
            "assert mayor_de_dos(0, -1) == 0",
        ),
        reference_solution=(
            "def mayor_de_dos(a, b):\n"
            "    return a if a >= b else b"
        ),
    ),
    CodingTask(
        name="celsius_a_fahrenheit",
        difficulty=1,
        prompt="Escribí una función en Python llamada celsius_a_fahrenheit(c) que convierta grados Celsius a Fahrenheit.",
        tests=(
            "assert celsius_a_fahrenheit(0) == 32",
            "assert celsius_a_fahrenheit(100) == 212",
            "assert celsius_a_fahrenheit(-40) == -40",
            "assert celsius_a_fahrenheit(25) == 77",
        ),
        reference_solution=(
            "def celsius_a_fahrenheit(c):\n"
            "    return c * 9 / 5 + 32"
        ),
    ),
    CodingTask(
        name="invertir",
        difficulty=1,
        prompt="Escribí una función en Python llamada invertir(texto) que devuelva la cadena invertida.",
        tests=(
            "assert invertir('hola') == 'aloh'",
            "assert invertir('') == ''",
            "assert invertir('abc') == 'cba'",
            "assert invertir('12345') == '54321'",
        ),
        reference_solution=(
            "def invertir(texto):\n"
            "    return texto[::-1]"
        ),
    ),
    CodingTask(
        name="es_positiva",
        difficulty=1,
        prompt="Escribí una función en Python llamada es_positiva(n) que devuelva True si la cantidad n es mayor que 0 y False en caso contrario.",
        tests=(
            "assert es_positiva(5) is True",
            "assert es_positiva(0) is False",
            "assert es_positiva(-3) is False",
            "assert es_positiva(0.1) is True",
        ),
        reference_solution=(
            "def es_positiva(n):\n"
            "    return n > 0"
        ),
    ),
    CodingTask(
        name="ultimo_elemento",
        difficulty=1,
        prompt="Escribí una función en Python llamada ultimo_elemento(lista) que devuelva el último elemento de lista, o None si la lista está vacía.",
        tests=(
            "assert ultimo_elemento([10, 20, 30]) == 30",
            "assert ultimo_elemento(['a']) == 'a'",
            "assert ultimo_elemento([]) is None",
            "assert ultimo_elemento([1, 2, 3, 4]) == 4",
        ),
        reference_solution=(
            "def ultimo_elemento(lista):\n"
            "    if not lista:\n"
            "        return None\n"
            "    return lista[-1]"
        ),
    ),
    CodingTask(
        name="repetir_texto",
        difficulty=1,
        prompt="Escribí una función en Python llamada repetir_texto(texto, n) que devuelva texto repetido n veces seguidas (o cadena vacía si n <= 0).",
        tests=(
            "assert repetir_texto('ha', 3) == 'hahaha'",
            "assert repetir_texto('sol', 1) == 'sol'",
            "assert repetir_texto('abc', 0) == ''",
            "assert repetir_texto('x', -2) == ''",
        ),
        reference_solution=(
            "def repetir_texto(texto, n):\n"
            "    if n <= 0:\n"
            "        return ''\n"
            "    return texto * n"
        ),
    ),
    CodingTask(
        name="valor_absoluto",
        difficulty=1,
        prompt="Escribí una función en Python llamada valor_absoluto(n) que devuelva el valor absoluto de n.",
        tests=(
            "assert valor_absoluto(-7) == 7",
            "assert valor_absoluto(5) == 5",
            "assert valor_absoluto(0) == 0",
            "assert valor_absoluto(-3.5) == 3.5",
        ),
        reference_solution=(
            "def valor_absoluto(n):\n"
            "    return -n if n < 0 else n"
        ),
    ),
    # =========================================================================
    # Tier 2: Listas y bucles (10 tareas)
    # =========================================================================
    CodingTask(
        name="sumar_lista",
        difficulty=2,
        prompt="Escribí una función en Python llamada sumar_lista(nums) que devuelva la suma de todos los números de la lista nums (0 si está vacía).",
        tests=(
            "assert sumar_lista([1, 2, 3, 4]) == 10",
            "assert sumar_lista([]) == 0",
            "assert sumar_lista([-2, 5, -3]) == 0",
            "assert sumar_lista([10]) == 10",
        ),
        reference_solution=(
            "def sumar_lista(nums):\n"
            "    total = 0\n"
            "    for n in nums:\n"
            "        total += n\n"
            "    return total"
        ),
    ),
    CodingTask(
        name="maximo_lista",
        difficulty=2,
        prompt="Escribí una función en Python llamada maximo_lista(nums) que devuelva el mayor número de una lista no vacía.",
        tests=(
            "assert maximo_lista([3, 9, 2]) == 9",
            "assert maximo_lista([-5, -1, -8]) == -1",
            "assert maximo_lista([7]) == 7",
            "assert maximo_lista([4, 4, 2]) == 4",
        ),
        reference_solution=(
            "def maximo_lista(nums):\n"
            "    mayor = nums[0]\n"
            "    for n in nums[1:]:\n"
            "        if n > mayor:\n"
            "            mayor = n\n"
            "    return mayor"
        ),
    ),
    CodingTask(
        name="minimo_lista",
        difficulty=2,
        prompt="Escribí una función en Python llamada minimo_lista(nums) que devuelva el menor número de una lista no vacía.",
        tests=(
            "assert minimo_lista([3, 9, 2]) == 2",
            "assert minimo_lista([-5, -1, -8]) == -8",
            "assert minimo_lista([7]) == 7",
            "assert minimo_lista([0, 4, 0]) == 0",
        ),
        reference_solution=(
            "def minimo_lista(nums):\n"
            "    menor = nums[0]\n"
            "    for n in nums[1:]:\n"
            "        if n < menor:\n"
            "            menor = n\n"
            "    return menor"
        ),
    ),
    CodingTask(
        name="filtrar_pares",
        difficulty=2,
        prompt="Escribí una función en Python llamada filtrar_pares(nums) que devuelva una lista con solo los números pares conservando el orden.",
        tests=(
            "assert filtrar_pares([1, 2, 3, 4, 6]) == [2, 4, 6]",
            "assert filtrar_pares([1, 3, 5]) == []",
            "assert filtrar_pares([]) == []",
            "assert filtrar_pares([0, -2, 7, -4]) == [0, -2, -4]",
        ),
        reference_solution=(
            "def filtrar_pares(nums):\n"
            "    return [n for n in nums if n % 2 == 0]"
        ),
    ),
    CodingTask(
        name="contar_vocales",
        difficulty=2,
        prompt="Escribí una función en Python llamada contar_vocales(texto) que cuente las vocales (a, e, i, o, u) sin importar mayúsculas.",
        tests=(
            "assert contar_vocales('Hola Mundo') == 4",
            "assert contar_vocales('xyz') == 0",
            "assert contar_vocales('AEIOU') == 5",
            "assert contar_vocales('') == 0",
        ),
        reference_solution=(
            "def contar_vocales(texto):\n"
            "    return sum(1 for c in texto.lower() if c in 'aeiou')"
        ),
    ),
    CodingTask(
        name="promedio",
        difficulty=2,
        prompt="Escribí una función en Python llamada promedio(nums) que devuelva el promedio de una lista de números (0.0 si está vacía).",
        tests=(
            "assert promedio([2, 4, 6]) == 4",
            "assert promedio([10]) == 10",
            "assert promedio([1, 2]) == 1.5",
            "assert promedio([]) == 0",
        ),
        reference_solution=(
            "def promedio(nums):\n"
            "    if not nums:\n"
            "        return 0.0\n"
            "    return sum(nums) / len(nums)"
        ),
    ),
    CodingTask(
        name="contar_palabras",
        difficulty=2,
        prompt="Escribí una función en Python llamada contar_palabras(frase) que devuelva cuántas palabras tiene frase.",
        tests=(
            "assert contar_palabras('hola mundo cruel') == 3",
            "assert contar_palabras('') == 0",
            "assert contar_palabras('   hola   mundo  ') == 2",
            "assert contar_palabras('python') == 1",
        ),
        reference_solution=(
            "def contar_palabras(frase):\n"
            "    return len(frase.split())"
        ),
    ),
    CodingTask(
        name="sin_duplicados",
        difficulty=2,
        prompt="Escribí una función en Python llamada sin_duplicados(items) que elimine elementos repetidos conservando el orden de aparición.",
        tests=(
            "assert sin_duplicados([1, 2, 1, 3, 2]) == [1, 2, 3]",
            "assert sin_duplicados([]) == []",
            "assert sin_duplicados(['a', 'b', 'a', 'c']) == ['a', 'b', 'c']",
            "assert sin_duplicados([5, 5, 5]) == [5]",
        ),
        reference_solution=(
            "def sin_duplicados(items):\n"
            "    vistos = set()\n"
            "    resultado = []\n"
            "    for item in items:\n"
            "        if item not in vistos:\n"
            "            vistos.add(item)\n"
            "            resultado.append(item)\n"
            "    return resultado"
        ),
    ),
    CodingTask(
        name="producto_lista",
        difficulty=2,
        prompt="Escribí una función en Python llamada producto_lista(nums) que devuelva el producto de todos los números de nums (1 si está vacía).",
        tests=(
            "assert producto_lista([2, 3, 4]) == 24",
            "assert producto_lista([]) == 1",
            "assert producto_lista([5, 0, 9]) == 0",
            "assert producto_lista([-2, 3, -4]) == 24",
        ),
        reference_solution=(
            "def producto_lista(nums):\n"
            "    prod = 1\n"
            "    for n in nums:\n"
            "        prod *= n\n"
            "    return prod"
        ),
    ),
    CodingTask(
        name="tabla_multiplicar",
        difficulty=2,
        prompt="Escribí una función en Python llamada tabla_multiplicar(n, hasta=10) que devuelva una lista con los múltiplos de n desde n*1 hasta n*hasta.",
        tests=(
            "assert tabla_multiplicar(3) == [3, 6, 9, 12, 15, 18, 21, 24, 27, 30]",
            "assert tabla_multiplicar(5, 4) == [5, 10, 15, 20]",
            "assert tabla_multiplicar(0, 3) == [0, 0, 0]",
            "assert tabla_multiplicar(7, 0) == []",
        ),
        reference_solution=(
            "def tabla_multiplicar(n, hasta=10):\n"
            "    return [n * i for i in range(1, hasta + 1)]"
        ),
    ),
    # =========================================================================
    # Tier 3: Estructuras, cadenas y matemática (10 tareas)
    # =========================================================================
    CodingTask(
        name="es_palindromo",
        difficulty=3,
        prompt="Escribí una función en Python llamada es_palindromo(texto) que devuelva True si texto es palíndromo ignorando espacios y mayúsculas.",
        tests=(
            "assert es_palindromo('Anita lava la tina') is True",
            "assert es_palindromo('reconocer') is True",
            "assert es_palindromo('python') is False",
            "assert es_palindromo('') is True",
        ),
        reference_solution=(
            "def es_palindromo(texto):\n"
            "    limpio = ''.join(c.lower() for c in texto if not c.isspace())\n"
            "    return limpio == limpio[::-1]"
        ),
    ),
    CodingTask(
        name="factorial",
        difficulty=3,
        prompt="Escribí una función en Python llamada factorial(n) que devuelva el factorial de un entero n >= 0.",
        tests=(
            "assert factorial(0) == 1",
            "assert factorial(1) == 1",
            "assert factorial(5) == 120",
            "assert factorial(6) == 720",
        ),
        reference_solution=(
            "def factorial(n):\n"
            "    res = 1\n"
            "    for i in range(2, n + 1):\n"
            "        res *= i\n"
            "    return res"
        ),
    ),
    CodingTask(
        name="fibonacci",
        difficulty=3,
        prompt="Escribí una función en Python llamada fibonacci(n) que devuelva el n-ésimo número de Fibonacci (con fibonacci(0) == 0 y fibonacci(1) == 1).",
        tests=(
            "assert fibonacci(0) == 0",
            "assert fibonacci(1) == 1",
            "assert fibonacci(7) == 13",
            "assert fibonacci(10) == 55",
        ),
        reference_solution=(
            "def fibonacci(n):\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a"
        ),
    ),
    CodingTask(
        name="es_primo",
        difficulty=3,
        prompt="Escribí una función en Python llamada es_primo(n) que devuelva True si n es primo y False en caso contrario.",
        tests=(
            "assert es_primo(2) is True",
            "assert es_primo(17) is True",
            "assert es_primo(1) is False",
            "assert es_primo(9) is False",
        ),
        reference_solution=(
            "def es_primo(n):\n"
            "    if n < 2:\n"
            "        return False\n"
            "    if n == 2:\n"
            "        return True\n"
            "    if n % 2 == 0:\n"
            "        return False\n"
            "    i = 3\n"
            "    while i * i <= n:\n"
            "        if n % i == 0:\n"
            "            return False\n"
            "        i += 2\n"
            "    return True"
        ),
    ),
    CodingTask(
        name="sumar_digitos",
        difficulty=3,
        prompt="Escribí una función en Python llamada sumar_digitos(n) que devuelva la suma de los dígitos de un entero no negativo n.",
        tests=(
            "assert sumar_digitos(123) == 6",
            "assert sumar_digitos(0) == 0",
            "assert sumar_digitos(909) == 18",
            "assert sumar_digitos(4567) == 22",
        ),
        reference_solution=(
            "def sumar_digitos(n):\n"
            "    n = abs(n)\n"
            "    total = 0\n"
            "    while n > 0:\n"
            "        total += n % 10\n"
            "        n //= 10\n"
            "    return total"
        ),
    ),
    CodingTask(
        name="mcd",
        difficulty=3,
        prompt="Escribí una función en Python llamada mcd(a, b) que devuelva el máximo común divisor no negativo de dos enteros a y b.",
        tests=(
            "assert mcd(12, 18) == 6",
            "assert mcd(7, 13) == 1",
            "assert mcd(0, 5) == 5",
            "assert mcd(-24, 36) == 12",
        ),
        reference_solution=(
            "def mcd(a, b):\n"
            "    a, b = abs(a), abs(b)\n"
            "    while b:\n"
            "        a, b = b, a % b\n"
            "    return a"
        ),
    ),
    CodingTask(
        name="mcm",
        difficulty=3,
        prompt="Escribí una función en Python llamada mcm(a, b) que devuelva el mínimo común múltiplo no negativo de dos enteros a y b (0 si alguno es 0).",
        tests=(
            "assert mcm(4, 6) == 12",
            "assert mcm(5, 7) == 35",
            "assert mcm(0, 8) == 0",
            "assert mcm(-6, 8) == 24",
        ),
        reference_solution=(
            "def mcm(a, b):\n"
            "    a, b = abs(a), abs(b)\n"
            "    if a == 0 or b == 0:\n"
            "        return 0\n"
            "    x, y = a, b\n"
            "    while y:\n"
            "        x, y = y, x % y\n"
            "    return (a // x) * b"
        ),
    ),
    CodingTask(
        name="contar_frecuencias",
        difficulty=3,
        prompt="Escribí una función en Python llamada contar_frecuencias(items) que devuelva un diccionario con la cantidad de apariciones de cada elemento en items.",
        tests=(
            "assert contar_frecuencias(['a', 'b', 'a', 'c', 'a']) == {'a': 3, 'b': 1, 'c': 1}",
            "assert contar_frecuencias([]) == {}",
            "assert contar_frecuencias([1, 2, 2, 3]) == {1: 1, 2: 2, 3: 1}",
            "assert contar_frecuencias('aba') == {'a': 2, 'b': 1}",
        ),
        reference_solution=(
            "def contar_frecuencias(items):\n"
            "    conteo = {}\n"
            "    for item in items:\n"
            "        conteo[item] = conteo.get(item, 0) + 1\n"
            "    return conteo"
        ),
    ),
    CodingTask(
        name="invertir_diccionario",
        difficulty=3,
        prompt="Escribí una función en Python llamada invertir_diccionario(d) que devuelva un nuevo diccionario intercambiando claves y valores (suponiendo valores únicos).",
        tests=(
            "assert invertir_diccionario({'a': 1, 'b': 2}) == {1: 'a', 2: 'b'}",
            "assert invertir_diccionario({}) == {}",
            "assert invertir_diccionario({'uno': 'one', 'dos': 'two'}) == {'one': 'uno', 'two': 'dos'}",
            "assert invertir_diccionario({10: 'x'}) == {'x': 10}",
        ),
        reference_solution=(
            "def invertir_diccionario(d):\n"
            "    return {v: k for k, v in d.items()}"
        ),
    ),
    CodingTask(
        name="segundo_mayor",
        difficulty=3,
        prompt="Escribí una función en Python llamada segundo_mayor(nums) que devuelva el segundo número distinto más grande de nums, o None si hay menos de dos valores distintos.",
        tests=(
            "assert segundo_mayor([10, 5, 8, 20]) == 10",
            "assert segundo_mayor([5, 5, 3]) == 3",
            "assert segundo_mayor([7, 7]) is None",
            "assert segundo_mayor([-1, -5, -3]) == -3",
        ),
        reference_solution=(
            "def segundo_mayor(nums):\n"
            "    unicos = sorted(set(nums), reverse=True)\n"
            "    if len(unicos) < 2:\n"
            "        return None\n"
            "    return unicos[1]"
        ),
    ),
    # =========================================================================
    # Tier 4: Algoritmos y lógica (10 tareas)
    # =========================================================================
    CodingTask(
        name="es_anagrama",
        difficulty=4,
        prompt="Escribí una función en Python llamada es_anagrama(a, b) que devuelva True si a y b son anagramas ignorando espacios y mayúsculas.",
        tests=(
            "assert es_anagrama('Roma', 'Amor') is True",
            "assert es_anagrama('hola', 'adios') is False",
            "assert es_anagrama('Riesgo', 'Sergio') is True",
            "assert es_anagrama('aab', 'abb') is False",
        ),
        reference_solution=(
            "def es_anagrama(a, b):\n"
            "    limpio_a = sorted(c.lower() for c in a if not c.isspace())\n"
            "    limpio_b = sorted(c.lower() for c in b if not c.isspace())\n"
            "    return limpio_a == limpio_b"
        ),
    ),
    CodingTask(
        name="parentesis_balanceados",
        difficulty=4,
        prompt="Escribí una función en Python llamada parentesis_balanceados(texto) que devuelva True si los símbolos '()[]{}' en texto están balanceados y False en caso contrario.",
        tests=(
            "assert parentesis_balanceados('({[]})') is True",
            "assert parentesis_balanceados('([)]') is False",
            "assert parentesis_balanceados('((a+b)*[c-d])') is True",
            "assert parentesis_balanceados('(()') is False",
        ),
        reference_solution=(
            "def parentesis_balanceados(texto):\n"
            "    pares = {')': '(', ']': '[', '}': '{'}\n"
            "    abiertos = set(pares.values())\n"
            "    pila = []\n"
            "    for c in texto:\n"
            "        if c in abiertos:\n"
            "            pila.append(c)\n"
            "        elif c in pares:\n"
            "            if not pila or pila.pop() != pares[c]:\n"
            "                return False\n"
            "    return len(pila) == 0"
        ),
    ),
    CodingTask(
        name="busqueda_binaria",
        difficulty=4,
        prompt="Escribí una función en Python llamada busqueda_binaria(nums, objetivo) que devuelva el índice de objetivo en la lista ordenada ascendente nums, o -1 si no existe.",
        tests=(
            "assert busqueda_binaria([1, 3, 5, 7, 9], 7) == 3",
            "assert busqueda_binaria([1, 3, 5, 7, 9], 4) == -1",
            "assert busqueda_binaria([], 5) == -1",
            "assert busqueda_binaria([10], 10) == 0",
        ),
        reference_solution=(
            "def busqueda_binaria(nums, objetivo):\n"
            "    izq, der = 0, len(nums) - 1\n"
            "    while izq <= der:\n"
            "        mid = (izq + der) // 2\n"
            "        if nums[mid] == objetivo:\n"
            "            return mid\n"
            "        if nums[mid] < objetivo:\n"
            "            izq = mid + 1\n"
            "        else:\n"
            "            der = mid - 1\n"
            "    return -1"
        ),
    ),
    CodingTask(
        name="aplanar_lista",
        difficulty=4,
        prompt="Escribí una función en Python llamada aplanar_lista(anidada) que aplane recursivamente una lista con sublistas anidadas de cualquier profundidad en una lista plana.",
        tests=(
            "assert aplanar_lista([1, [2, [3, 4]], 5]) == [1, 2, 3, 4, 5]",
            "assert aplanar_lista([]) == []",
            "assert aplanar_lista([[[1]], [], [2, 3]]) == [1, 2, 3]",
            "assert aplanar_lista(['a', ['b', 'c']]) == ['a', 'b', 'c']",
        ),
        reference_solution=(
            "def aplanar_lista(anidada):\n"
            "    resultado = []\n"
            "    for elem in anidada:\n"
            "        if isinstance(elem, list):\n"
            "            resultado.extend(aplanar_lista(elem))\n"
            "        else:\n"
            "            resultado.append(elem)\n"
            "    return resultado"
        ),
    ),
    CodingTask(
        name="rotar_lista",
        difficulty=4,
        prompt="Escribí una función en Python llamada rotar_lista(items, k) que devuelva una nueva lista con los elementos de items rotados k posiciones hacia la derecha.",
        tests=(
            "assert rotar_lista([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]",
            "assert rotar_lista([1, 2, 3], 5) == [2, 3, 1]",
            "assert rotar_lista([1, 2, 3], 0) == [1, 2, 3]",
            "assert rotar_lista([], 3) == []",
        ),
        reference_solution=(
            "def rotar_lista(items, k):\n"
            "    if not items:\n"
            "        return []\n"
            "    shift = k % len(items)\n"
            "    if shift == 0:\n"
            "        return list(items)\n"
            "    return items[-shift:] + items[:-shift]"
        ),
    ),
    CodingTask(
        name="rle_comprimir",
        difficulty=4,
        prompt="Escribí una función en Python llamada rle_comprimir(texto) que comprima texto usando Run-Length Encoding devolviendo cada carácter seguido de su cantidad consecutiva (ej: 'aaabbc' -> 'a3b2c1').",
        tests=(
            "assert rle_comprimir('aaabbc') == 'a3b2c1'",
            "assert rle_comprimir('') == ''",
            "assert rle_comprimir('abcd') == 'a1b1c1d1'",
            "assert rle_comprimir('xxxxaa') == 'x4a2'",
        ),
        reference_solution=(
            "def rle_comprimir(texto):\n"
            "    if not texto:\n"
            "        return ''\n"
            "    partes = []\n"
            "    actual = texto[0]\n"
            "    cuenta = 1\n"
            "    for c in texto[1:]:\n"
            "        if c == actual:\n"
            "            cuenta += 1\n"
            "        else:\n"
            "            partes.append(f'{actual}{cuenta}')\n"
            "            actual = c\n"
            "            cuenta = 1\n"
            "    partes.append(f'{actual}{cuenta}')\n"
            "    return ''.join(partes)"
        ),
    ),
    CodingTask(
        name="es_subsecuencia",
        difficulty=4,
        prompt="Escribí una función en Python llamada es_subsecuencia(sub, texto) que devuelva True si todos los caracteres de sub aparecen en texto en el mismo orden.",
        tests=(
            "assert es_subsecuencia('ace', 'abcde') is True",
            "assert es_subsecuencia('aec', 'abcde') is False",
            "assert es_subsecuencia('', 'abc') is True",
            "assert es_subsecuencia('abc', 'ab') is False",
        ),
        reference_solution=(
            "def es_subsecuencia(sub, texto):\n"
            "    it = iter(texto)\n"
            "    return all(c in it for c in sub)"
        ),
    ),
    CodingTask(
        name="dos_sumas",
        difficulty=4,
        prompt="Escribí una función en Python llamada dos_sumas(nums, objetivo) que devuelva una tupla (i, j) con los índices (i < j) de dos elementos distintos que sumen objetivo, o None si no hay solución.",
        tests=(
            "assert dos_sumas([2, 7, 11, 15], 9) == (0, 1)",
            "assert dos_sumas([3, 2, 4], 6) == (1, 2)",
            "assert dos_sumas([1, 2, 3], 7) is None",
            "assert dos_sumas([3, 3], 6) == (0, 1)",
        ),
        reference_solution=(
            "def dos_sumas(nums, objetivo):\n"
            "    vistos = {}\n"
            "    for i, n in enumerate(nums):\n"
            "        comp = objetivo - n\n"
            "        if comp in vistos:\n"
            "            return (vistos[comp], i)\n"
            "        if n not in vistos:\n"
            "            vistos[n] = i\n"
            "    return None"
        ),
    ),
    CodingTask(
        name="interseccion_ordenada",
        difficulty=4,
        prompt="Escribí una función en Python llamada interseccion_ordenada(a, b) que reciba dos listas ordenadas ascendentemente y devuelva una lista ordenada sin duplicados con los elementos comunes.",
        tests=(
            "assert interseccion_ordenada([1, 2, 2, 4, 6], [2, 2, 3, 6, 8]) == [2, 6]",
            "assert interseccion_ordenada([1, 3, 5], [2, 4, 6]) == []",
            "assert interseccion_ordenada([], [1, 2]) == []",
            "assert interseccion_ordenada([-3, 0, 5], [-3, 0, 5]) == [-3, 0, 5]",
        ),
        reference_solution=(
            "def interseccion_ordenada(a, b):\n"
            "    i = j = 0\n"
            "    res = []\n"
            "    while i < len(a) and j < len(b):\n"
            "        if a[i] == b[j]:\n"
            "            if not res or res[-1] != a[i]:\n"
            "                res.append(a[i])\n"
            "            i += 1\n"
            "            j += 1\n"
            "        elif a[i] < b[j]:\n"
            "            i += 1\n"
            "        else:\n"
            "            j += 1\n"
            "    return res"
        ),
    ),
    CodingTask(
        name="fusionar_ordenadas",
        difficulty=4,
        prompt="Escribí una función en Python llamada fusionar_ordenadas(a, b) que reciba dos listas ordenadas ascendentemente y devuelva una nueva lista ordenada con todos los elementos de ambas.",
        tests=(
            "assert fusionar_ordenadas([1, 3, 5], [2, 4, 6]) == [1, 2, 3, 4, 5, 6]",
            "assert fusionar_ordenadas([1, 2, 2], [2, 3]) == [1, 2, 2, 2, 3]",
            "assert fusionar_ordenadas([], [1, 2]) == [1, 2]",
            "assert fusionar_ordenadas([-5, 0], [-3, 4]) == [-5, -3, 0, 4]",
        ),
        reference_solution=(
            "def fusionar_ordenadas(a, b):\n"
            "    i = j = 0\n"
            "    res = []\n"
            "    while i < len(a) and j < len(b):\n"
            "        if a[i] <= b[j]:\n"
            "            res.append(a[i])\n"
            "            i += 1\n"
            "        else:\n"
            "            res.append(b[j])\n"
            "            j += 1\n"
            "    res.extend(a[i:])\n"
            "    res.extend(b[j:])\n"
            "    return res"
        ),
    ),
)


def _split_tasks(tasks: Tuple[CodingTask, ...]) -> Tuple[Tuple[CodingTask, ...], Tuple[CodingTask, ...]]:
    """Divide las tareas en entrenamiento (8 por nivel) y evaluación (2 por nivel)."""
    train = []
    eval_ = []
    for tier in (1, 2, 3, 4):
        tier_tasks = [t for t in tasks if t.difficulty == tier]
        train.extend(tier_tasks[:8])
        eval_.extend(tier_tasks[8:])
    return tuple(train), tuple(eval_)


TRAIN_TASKS, EVAL_TASKS = _split_tasks(GRPO_TASKS)

__all__ = ["CodingTask", "GRPO_TASKS", "TRAIN_TASKS", "EVAL_TASKS"]
