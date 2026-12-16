#!/usr/bin/env python3
"""03 - Generar JSONL propio de codigo en espanol (Python, JavaScript, HTML/CSS, depuracion).

Objetivo:
    Crear pares {"user","assistant","source","kind","lang"} de codigo en espanol
    (explicaciones, problemas con bloque de razonamiento, depuracion) para
    complementar el dataset base con ejemplos curados de Python, JavaScript y HTML/CSS.

Base requerida:
    Ninguna. Opcional: --extra_jsonl con lineas {"user","assistant"} propias.

Salida:
    <work_dir>/data/code_sft_extra.jsonl (o --out). Default work_dir=/content/mi_llm.

Costo aproximado T4:
    Menos de 1 minuto (solo CPU, no necesita GPU).

Orden recomendado:
    Paso 3 de 20. Antes: 02. Despues: 04_curar_sft_codigo.py.

Uso:
    python3 /content/training_scripts/03_datos_codigo_jsonl.py --work_dir /content/mi_llm [--repeat 1] [--dry_run]
"""

import json
import os
from collections import Counter

import _common as common


PAIRS = [
    # ------------------------- Python: explicaciones -------------------------
    ("explicacion", "python", "Explica que es una variable en Python con un ejemplo.", """Una variable es un nombre que apunta a un valor en memoria. En Python no se declara el tipo: se asigna con `=` y el tipo se deduce del valor.

```python
edad = 30          # int
nombre = "Ana"     # str
altura = 1.68      # float
es_mayor = True    # bool
print(edad, nombre, altura, es_mayor)
```

Los nombres pueden tener letras, numeros y `_`, pero no empezar con numeros. Por convencion se usa `snake_case` (por ejemplo `total_pedidos`)."""),
    ("explicacion", "python", "Cual es la diferencia entre == e is en Python?", """`==` compara el VALOR de dos objetos; `is` compara si son el MISMO objeto en memoria (identidad).

```python
a = [1, 2, 3]
b = [1, 2, 3]
c = a

print(a == b)   # True  -> mismo contenido
print(a is b)   # False -> son listas distintas
print(a is c)   # True  -> c apunta a la misma lista que a
```

Regla practica: usar `==` para comparar valores y `is` solo con `None`, `True` y `False` (por ejemplo `if x is None:`)."""),
    ("explicacion", "python", "Que es una funcion lambda en Python y cuando conviene usarla?", """Una lambda es una funcion anonima de una sola expresion. Se escribe `lambda parametros: expresion` y devuelve el resultado de esa expresion.

```python
doble = lambda x: x * 2
print(doble(5))  # 10

personas = [("Ana", 30), ("Luis", 25)]
ordenadas = sorted(personas, key=lambda p: p[1])
print(ordenadas)  # [('Luis', 25), ('Ana', 30)]
```

Conviene usarla cuando se necesita una funcion corta como argumento (`sorted`, `map`, `filter`). Si la logica tiene varias lineas o se repite, es mejor `def` con nombre."""),
    ("explicacion", "python", "Como se usa try/except para manejar errores en Python?", """`try` ejecuta codigo que puede fallar y `except` captura una excepcion concreta para manejarla sin que el programa se corte.

```python
try:
    numero = int(input("Ingresa un numero: "))
    print(10 / numero)
except ValueError:
    print("Eso no es un numero valido.")
except ZeroDivisionError:
    print("No se puede dividir por cero.")
finally:
    print("Fin del intento.")
```

Conviene capturar excepciones especificas (`ValueError`, `ZeroDivisionError`) y no un `except:` vacio, para no ocultar errores."""),
    ("explicacion", "python", "Que diferencia hay entre append y extend en las listas de Python?", """`append(x)` agrega UN elemento al final de la lista; `extend(iterable)` agrega TODOS los elementos de otro iterable.

```python
lista = [1, 2, 3]
lista.append([4, 5])
print(lista)        # [1, 2, 3, [4, 5]]

lista = [1, 2, 3]
lista.extend([4, 5])
print(lista)        # [1, 2, 3, 4, 5]
```

Si queres concatenar otra lista elemento por elemento, usa `extend` (o `lista + otra_lista`)."""),
    # ------------------------- Python: problemas -------------------------
    ("problema", "python", "Escribi una funcion factorial(n) en Python que calcule el factorial de n.", """<think>
1. Si n es 0 o 1, el factorial vale 1.
2. Recorrer los enteros desde 2 hasta n multiplicando un acumulador.
3. Devolver el acumulador.
</think>

```python
def factorial(n):
    resultado = 1
    for i in range(2, n + 1):
        resultado *= i
    return resultado
```"""),
    ("problema", "python", "Escribi una funcion es_primo(n) en Python que devuelva True si n es primo.", """<think>
1. Si n es menor que 2, no es primo.
2. Probar divisores desde 2 hasta la raiz cuadrada de n.
3. Si algun divisor da resto 0, devolver False; si ninguno divide, devolver True.
</think>

```python
def es_primo(n):
    if n < 2:
        return False
    for i in range(2, int(n ** 0.5) + 1):
        if n % i == 0:
            return False
    return True
```"""),
    ("problema", "python", "Escribi una funcion contar_vocales(texto) en Python que cuente las vocales de una cadena.", """<think>
1. Definir una cadena con las vocales en minuscula y mayuscula, incluyendo tildes.
2. Recorrer el texto y contar cuantos caracteres pertenecen a esa cadena.
3. Devolver el total.
</think>

```python
def contar_vocales(texto):
    vocales = "aeiouAEIOU"
    return sum(1 for letra in texto if letra in vocales)
```"""),
    ("problema", "python", "Escribi una funcion invertir_cadena(texto) en Python que devuelva el texto al reves.", """<think>
1. En Python una cadena se puede recorrer con indices negativos.
2. El slice [::-1] devuelve los caracteres en orden inverso.
3. Devolver el resultado.
</think>

```python
def invertir_cadena(texto):
    return texto[::-1]
```"""),
    ("problema", "python", "Escribi una funcion sumar_pares(numeros) en Python que sume solo los numeros pares de una lista.", """<think>
1. Iniciar un acumulador en 0.
2. Recorrer la lista y sumar solo los numeros cuyo resto al dividir por 2 es 0.
3. Devolver el acumulador.
</think>

```python
def sumar_pares(numeros):
    total = 0
    for n in numeros:
        if n % 2 == 0:
            total += n
    return total
```"""),
    ("problema", "python", "Escribi una funcion frecuencia_palabras(texto) en Python que devuelva un diccionario con la cantidad de veces que aparece cada palabra.", """<think>
1. Pasar el texto a minusculas y reemplazar puntos y comas por espacios.
2. Separar en palabras con split().
3. Contar cada palabra en un diccionario usando get().
4. Devolver el diccionario.
</think>

```python
def frecuencia_palabras(texto):
    limpio = texto.lower().replace(".", " ").replace(",", " ")
    conteo = {}
    for palabra in limpio.split():
        conteo[palabra] = conteo.get(palabra, 0) + 1
    return conteo
```"""),
    ("problema", "python", "Escribi una funcion fibonacci(n) en Python que devuelva una lista con los primeros n numeros de Fibonacci.", """<think>
1. Empezar con una lista vacia y los valores a = 0, b = 1.
2. Repetir n veces: agregar a a la lista y actualizar a, b = b, a + b.
3. Devolver la lista con los primeros n numeros.
</think>

```python
def fibonacci(n):
    secuencia = []
    a, b = 0, 1
    for _ in range(n):
        secuencia.append(a)
        a, b = b, a + b
    return secuencia
```"""),
    # ------------------------- JavaScript -------------------------
    ("explicacion", "javascript", "Cual es la diferencia entre let, const y var en JavaScript?", """En JavaScript moderno se usan `let` y `const` en lugar de `var`:

- `const`: declara una constante; no se puede reasignar (si es objeto o array, su contenido si puede modificarse).
- `let`: declara una variable reasignable con alcance de bloque `{ }`.
- `var`: forma antigua, con alcance de funcion y problemas de hoisting; se evita en codigo nuevo.

```javascript
const nombre = "Ana";
let contador = 0;
contador = contador + 1;

const frutas = ["manzana"];
frutas.push("pera");  // permitido: se modifica el contenido
```"""),
    ("explicacion", "javascript", "Explica que hacen map y filter en JavaScript con un ejemplo.", """`map()` crea un array nuevo aplicando una funcion a cada elemento; `filter()` crea un array nuevo solo con los elementos que cumplen una condicion.

```javascript
const numeros = [1, 2, 3, 4, 5];
const dobles = numeros.map((n) => n * 2);
console.log(dobles);  // [2, 4, 6, 8, 10]

const pares = numeros.filter((n) => n % 2 === 0);
console.log(pares);   // [2, 4]
```

No modifican el array original y se pueden encadenar: `numeros.filter((n) => n > 2).map((n) => n * 10)`."""),
    ("explicacion", "javascript", "Como funciona addEventListener en JavaScript?", """`addEventListener` registra una funcion (callback) que se ejecuta cuando ocurre un evento sobre un elemento del DOM, por ejemplo un clic.

```javascript
const boton = document.getElementById("btn");
boton.addEventListener("click", () => {
  console.log("Hiciste clic");
});
```

Ventaja frente a `onclick`: permite agregar varios listeners al mismo evento y quitarlos con `removeEventListener`."""),
    ("problema", "javascript", "Escribi una funcion en JavaScript llamada sumarArray que reciba un array de numeros y devuelva la suma.", """<think>
1. Recibir un array de numeros.
2. Recorrerlo con un bucle for y acumular la suma en una variable que empieza en 0.
3. Devolver la suma total.
</think>

```javascript
function sumarArray(numeros) {
  let total = 0;
  for (let i = 0; i < numeros.length; i++) {
    total += numeros[i];
  }
  return total;
}
```"""),
    ("problema", "javascript", "Escribi una funcion esPalindromo(texto) en JavaScript que devuelva true si el texto es un palindromo.", """<think>
1. Pasar el texto a minusculas y quitar los espacios.
2. Recorrer la mitad de la cadena comparando el caracter de la izquierda con el de la derecha.
3. Si todos coinciden, devolver true; si alguno difiere, devolver false.
</think>

```javascript
function esPalindromo(texto) {
  const limpio = texto.toLowerCase().replace(/ /g, "");
  for (let i = 0; i < Math.floor(limpio.length / 2); i++) {
    if (limpio[i] !== limpio[limpio.length - 1 - i]) {
      return false;
    }
  }
  return true;
}
```"""),
    # ------------------------- HTML / CSS -------------------------
    ("explicacion", "html", "Cual es la estructura basica de un documento HTML5?", """Un documento HTML5 basico tiene esta estructura:

```html
<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Mi pagina</title>
</head>
<body>
  <h1>Hola mundo</h1>
  <p>Mi primer parrafo.</p>
</body>
</html>
```

- `<!DOCTYPE html>` indica al navegador que use el modo estandar.
- `<head>` guarda metadatos y el titulo de la pestana.
- `<body>` contiene lo visible de la pagina."""),
    ("explicacion", "css", "Como centro un div horizontal y verticalmente con Flexbox?", """Para centrar un elemento horizontal y verticalmente con Flexbox, converti al contenedor en `display: flex` y centra en ambos ejes:

```css
.contenedor {
  display: flex;
  justify-content: center;  /* horizontal */
  align-items: center;      /* vertical */
  height: 100vh;            /* alto de la ventana para centrar en vertical */
}
```

```html
<div class="contenedor">
  <p>Contenido centrado</p>
</div>
```

`100vh` equivale al 100 % de la altura visible del navegador."""),
    ("explicacion", "css", "Como cambio el color de un boton cuando paso el mouse por encima con CSS?", """La pseudo-clase `:hover` aplica estilos cuando el puntero del mouse pasa por encima de un elemento.

```css
button {
  background-color: #2563eb;
  color: white;
  border: none;
  padding: 10px 20px;
  border-radius: 6px;
  cursor: pointer;
}

button:hover {
  background-color: #1d4ed8;
}
```

Tambien sirve para enlaces, tarjetas o filas de una tabla: `a:hover { text-decoration: underline; }`."""),
    ("explicacion", "html+js", "Como hago un boton que cambie el texto de un parrafo con JavaScript?", """Se puede usar `document.getElementById` para obtener el parrafo y el boton, y cambiar `textContent` dentro del listener de clic.

```html
<p id="texto">Texto original</p>
<button id="cambiar">Cambiar texto</button>

<script>
  const parrafo = document.getElementById("texto");
  const boton = document.getElementById("cambiar");

  boton.addEventListener("click", () => {
    parrafo.textContent = "Texto cambiado";
  });
</script>
```

El `<script>` va despues del HTML para que los elementos ya existan cuando se ejecuta."""),
    # ------------------------- Depuracion -------------------------
    ("depuracion", "python", "Por que este codigo da error: for i in range(5) print(i)?", """Falta el signo de dos puntos (`:`) al final de la linea de cabecera del bucle `for`, que en Python es obligatorio. El cuerpo del bucle ademas debe ir indentado.

Incorrecto:

```python
for i in range(5) print(i)
```

Corregido:

```python
for i in range(5):
    print(i)
```

El mensaje tipico de este error es `SyntaxError: expected ':'`."""),
    ("depuracion", "python", "Por que falla if x = 5: en Python?", """En Python la asignacion se escribe con un solo `=` y la comparacion con `==`. Dentro de un `if`, `if x = 5:` produce un `SyntaxError`; debe ser `if x == 5:`.

Incorrecto:

```python
if x = 5:
    print("es cinco")
```

Corregido:

```python
if x == 5:
    print("es cinco")
```"""),
    ("depuracion", "javascript", "Por que document.getElementById devuelve null y falla addEventListener en JavaScript?", """Si el `<script>` se ejecuta antes de que exista el elemento HTML, `document.getElementById` devuelve `null` y luego `addEventListener` lanza `TypeError: Cannot read properties of null`.

Incorrecto (script en el `<head>`):

```html
<head>
  <script>
    document.getElementById("btn").addEventListener("click", () => {});
  </script>
</head>
<body>
  <button id="btn">Clic</button>
</body>
```

Soluciones:
1. Colocar el `<script>` antes de cerrar `</body>`.
2. Usar el atributo `defer` en el script del `<head>`.

```html
<script src="app.js" defer></script>
```"""),
    ("depuracion", "python", "Por que se produce IndexError en for i in range(len(lista) + 1)?", """El bucle recorre un indice de mas: `range(len(lista))` ya llega hasta el ultimo indice valido (len - 1). Al intentar acceder a `lista[len(lista)]` se produce `IndexError: list index out of range`.

Incorrecto:

```python
for i in range(len(lista) + 1):
    print(lista[i])
```

Corregido:

```python
for i in range(len(lista)):
    print(lista[i])
```

O directamente:

```python
for elemento in lista:
    print(elemento)
```"""),
]


def load_extra_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            user = (obj.get("user") or "").strip()
            assistant = (obj.get("assistant") or "").strip()
            if user and assistant:
                rows.append({
                    "user": user,
                    "assistant": assistant,
                    "source": str(obj.get("source") or "code-extra-usuario"),
                    "kind": str(obj.get("kind") or "extra"),
                    "lang": str(obj.get("lang") or "mixto"),
                })
    return rows


def iter_builtin_rows(repeat):
    for _ in range(repeat):
        for kind, lang, user, assistant in PAIRS:
            yield {
                "user": user,
                "assistant": assistant,
                "source": "code-extra-es",
                "kind": kind,
                "lang": lang,
            }


def main():
    common.utf8_stdout()
    parser = common.make_parser("03 - JSONL propio de codigo en espanol (Python, JS, HTML/CSS, depuracion).")
    parser.add_argument("--work_dir", default="/content/mi_llm", help="Carpeta base; salida por defecto <work_dir>/data/code_sft_extra.jsonl.")
    parser.add_argument("--out", default="", help="Ruta de salida explicita (opcional).")
    parser.add_argument("--extra_jsonl", default="", help="Opcional: JSONL propio {user, assistant} para sumar.")
    parser.add_argument("--repeat", type=int, default=1, help="Repeticiones de cada par (default 1; 04 aplica su propio --repeat).")
    common.add_dry_run(parser)
    args, _ = parser.parse_known_args()

    common.print_header("03 - JSONL propio de codigo (Python / JS / HTML-CSS)")
    common.check_repo(args.dry_run)
    if args.repeat < 1:
        common.fail("--repeat debe ser >= 1.")

    work_dir = os.path.abspath(args.work_dir)
    out_path = os.path.abspath(args.out) if args.out else os.path.join(work_dir, "data", "code_sft_extra.jsonl")

    user_rows = []
    if args.extra_jsonl:
        if os.path.exists(args.extra_jsonl):
            try:
                user_rows = load_extra_jsonl(args.extra_jsonl)
            except json.JSONDecodeError as exc:
                common.fail(f"--extra_jsonl no es JSONL valido: {exc}")
        elif args.dry_run:
            print(f"[dry-run] Aviso: no existe {args.extra_jsonl}; se omitiria.")
        else:
            common.fail(f"no existe --extra_jsonl: {args.extra_jsonl}")

    rows = list(iter_builtin_rows(args.repeat))
    extra_repeated = []
    for _ in range(args.repeat):
        extra_repeated.extend(user_rows)
    rows.extend(extra_repeated)

    kinds = Counter(row["kind"] for row in rows)
    langs = Counter(row["lang"] for row in rows)
    print(f"Pares propios: {len(PAIRS)} unicos x {args.repeat} = {len(PAIRS) * args.repeat}")
    if user_rows:
        print(f"Pares de --extra_jsonl: {len(user_rows)} unicos x {args.repeat} = {len(extra_repeated)}")
    print("Por tipo: " + ", ".join(f"{k}={v}" for k, v in sorted(kinds.items())))
    print("Por lenguaje: " + ", ".join(f"{k}={v}" for k, v in sorted(langs.items())))

    written = common.write_jsonl(out_path, rows, args.dry_run)
    print(f"Total escrito: {written} pares -> {out_path}")
    print("")
    print("Siguiente paso recomendado: 04_curar_sft_codigo.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
