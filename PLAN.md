# Plan: Agente Básico en Go — Arquitectura Agnóstica de Proveedor

## Context

El usuario quiere aprender los fundamentos de construcción de un agente desde cero en Go, usando una arquitectura que no dependa de un proveedor LLM específico. El agente usará una **interfaz Go** para abstraer el proveedor, con implementaciones concretas para **Anthropic** y **OpenAI** (compatible con Groq, Mistral, Together, etc.). El proyecto está en `D:\Proyectos\agentics-go-app` (completamente vacío).

El patrón central: enviar mensaje → recibir tool calls → ejecutar herramientas → devolver resultados → repetir hasta respuesta final.

---

## Estructura de Archivos

```
├── go.mod
├── main.go               # Entry point: selecciona proveedor, lee prompt, ejecuta agente
└── agent/
    ├── agent.go          # Struct Agent + loop Run() — solo conoce la interfaz llm.Client
    ├── tools.go          # Registry de herramientas (agnóstico al proveedor)
    └── llm/
        ├── llm.go        # Interfaz Client + tipos comunes (Message, ToolCall, etc.)
        ├── anthropic.go  # Implementación para la API de Anthropic
        └── openai.go     # Implementación para la API de OpenAI (y compatibles)
```

---

## Paso 1 — Inicializar módulo y dependencias

```powershell
go mod init agentics-go-app
go get github.com/anthropics/anthropic-sdk-go
go get github.com/sashabaranov/go-openai
```

---

## Paso 2 — `agent/llm/llm.go` — La interfaz y tipos comunes

Este archivo es el núcleo de la enseñanza sobre diseño de interfaces en Go.

```go
package llm

import "context"

// Client es la interfaz que todo proveedor debe implementar.
// El agente solo habla con esta interfaz, nunca con los SDKs directamente.
type Client interface {
    Chat(ctx context.Context, req ChatRequest) (ChatResponse, error)
}

// Tool define una herramienta que el LLM puede llamar.
type Tool struct {
    Name        string
    Description string
    InputSchema map[string]any // JSON Schema (propiedades)
}

// MessageRole representa el rol de un mensaje en la conversación.
type MessageRole string

const (
    RoleUser      MessageRole = "user"
    RoleAssistant MessageRole = "assistant"
    RoleTool      MessageRole = "tool"
)

// Message representa un turno en la conversación.
type Message struct {
    Role       MessageRole
    Content    string      // texto (para user/assistant)
    ToolCalls  []ToolCall  // no vacío cuando el assistant pide herramientas
    ToolResult *ToolResult // no nil cuando Role == RoleTool
}

// ToolCall es la solicitud del LLM para ejecutar una herramienta.
type ToolCall struct {
    ID    string
    Name  string
    Input []byte // JSON crudo con los parámetros
}

// ToolResult es el resultado de ejecutar una herramienta.
type ToolResult struct {
    ToolCallID string
    Content    string
    IsError    bool
}

// ChatRequest es lo que enviamos al LLM.
type ChatRequest struct {
    Messages []Message
    Tools    []Tool
}

// ChatResponse es lo que recibimos del LLM.
type ChatResponse struct {
    Message    Message
    StopReason string // "end_turn" o "tool_use"
}
```

---

## Paso 3 — `agent/llm/anthropic.go` — Implementación Anthropic

Traduce los tipos comunes al formato del SDK `github.com/anthropics/anthropic-sdk-go`.

**Puntos clave de la traducción:**
- `Message{Role: "tool"}` → los mensajes de herramientas DEBEN agruparse en UN solo `NewUserMessage(toolResults...)` (requisito de la API de Anthropic)
- `ToolCall.Input` ← `toolUse.JSON.Input.Raw()` casteado a `[]byte`
- `StopReason` ← `string(response.StopReason)` (normalizar a "end_turn" / "tool_use")
- `block.AsAny().(anthropic.ToolUseBlock)` — type assertion con value type, no puntero
- `ToolUnionParam{OfTool: &t}` — wrapper requerido (copiar antes de tomar dirección)

```go
type AnthropicClient struct {
    client *anthropic.Client
    model  anthropic.Model
}

func NewAnthropicClient(apiKey string) *AnthropicClient
```

---

## Paso 4 — `agent/llm/openai.go` — Implementación OpenAI

Traduce los tipos comunes al formato del SDK `github.com/sashabaranov/go-openai`.

**Puntos clave:**
- `Message{Role: "tool"}` → en OpenAI cada resultado es UN mensaje separado con `Role: "tool"` y `ToolCallID` (diferente a Anthropic)
- `ToolCall.Input` ← `toolCall.Function.Arguments` casteado a `[]byte`
- `StopReason` normalizar `"tool_calls"` → `"tool_use"` para unificar con la interfaz
- `FinishReason == openai.FinishReasonToolCalls` equivale al `StopReasonToolUse` de Anthropic
- `BaseURL` configurable → permite usar Groq, Mistral, Together con el mismo cliente

```go
type OpenAIClient struct {
    client *openai.Client
    model  string
}

func NewOpenAIClient(apiKey, model, baseURL string) *OpenAIClient
// baseURL vacío usa api.openai.com (por defecto)
// baseURL = "https://api.groq.com/openai/v1" → Groq
```

---

## Paso 5 — `agent/tools.go` — Registry agnóstico

```go
// Tool agrupa la definición (para el LLM) con el handler (función Go).
type Tool struct {
    Definition llm.Tool
    Handler    func(input []byte) (string, error)
}

type Registry map[string]Tool

func NewRegistry() Registry   // crea registry con las 3 herramientas
func (r Registry) ToLLMTools() []llm.Tool  // extrae solo las definiciones
func (r Registry) Execute(name string, input []byte) (string, error)
```

### 3 herramientas de demostración

| Herramienta        | Input JSON                      | Enseña                                        |
|--------------------|---------------------------------|-----------------------------------------------|
| `get_current_time` | ninguno                         | tool sin parámetros, integración sistema OS   |
| `calculator`       | `{"expression": "2 + 3 * 4"}`  | parser recursivo descendente ~60 líneas       |
| `get_weather`      | `{"location": "Madrid"}`        | datos mock → dónde conectar API real          |

---

## Paso 6 — `agent/agent.go` — El loop agéntico

El agent solo conoce `llm.Client` — nunca importa ni Anthropic ni OpenAI directamente.

```go
type Agent struct {
    client   llm.Client
    registry Registry
}

func New(client llm.Client) *Agent
```

### Loop `Run(ctx, userPrompt) (string, error)`

```
1. messages = [{Role: "user", Content: userPrompt}]
2. tools = registry.ToLLMTools()
3. LOOP:
   a. response, err = client.Chat(ctx, ChatRequest{messages, tools})
   b. messages = append(messages, response.Message)
   c. Si StopReason == "end_turn" → retornar response.Message.Content
   d. Para cada ToolCall en response.Message.ToolCalls:
      - result, err = registry.Execute(tc.Name, tc.Input)
      - messages = append(messages, Message{Role: "tool", ToolResult: &ToolResult{...}})
4. Cada implementación de Client sabe cómo agrupar/traducir los mensajes "tool"
```

---

## Paso 7 — `main.go` — Selección de proveedor

```go
provider := os.Getenv("LLM_PROVIDER") // "anthropic" (default) o "openai"

var client llm.Client
switch provider {
case "openai":
    client = llm.NewOpenAIClient(
        os.Getenv("OPENAI_API_KEY"),
        "gpt-4o-mini",
        os.Getenv("OPENAI_BASE_URL"), // vacío = OpenAI, o URL de Groq/Mistral
    )
default:
    client = llm.NewAnthropicClient(os.Getenv("ANTHROPIC_API_KEY"))
}

a := agent.New(client)
// loop de lectura interactivo con bufio.Scanner
```

---

## Cómo ejecutar

```powershell
# Con Anthropic (Claude)
$env:ANTHROPIC_API_KEY = "sk-ant-..."
go run .

# Con OpenAI
$env:LLM_PROVIDER = "openai"
$env:OPENAI_API_KEY = "sk-..."
go run .

# Con Groq (API compatible con OpenAI)
$env:LLM_PROVIDER = "openai"
$env:OPENAI_API_KEY = "gsk_..."
$env:OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
go run .
```

---

## Archivos a crear

| Archivo | Acción |
|---------|--------|
| `go.mod` | `go mod init` + `go get` de 2 SDKs |
| `main.go` | Entry point con selección de proveedor |
| `agent/agent.go` | Loop agéntico (solo usa `llm.Client`) |
| `agent/tools.go` | Registry + 3 herramientas |
| `agent/llm/llm.go` | Interfaz + tipos comunes |
| `agent/llm/anthropic.go` | Implementación Anthropic |
| `agent/llm/openai.go` | Implementación OpenAI/compatible |

## Lo que este proyecto enseña

1. **Interfaces Go** — cómo abstraer comportamiento (LLM provider) de implementación
2. **Tool calling** — el contrato LLM↔agente para herramientas en dos APIs distintas
3. **El loop agéntico** — el patrón fundamental de los agentes modernos
4. **Parser recursivo descendente** — implementación real sin dependencias externas
5. **APIs compatibles** — cómo un mismo código sirve a Groq, Mistral, Together, etc.
