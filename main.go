package main

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"strings"

	"agentics-go-app/agent"
	"agentics-go-app/agent/llm"
)

func main() {
	client, err := buildClient()
	if err != nil {
		fmt.Fprintln(os.Stderr, "Error:", err)
		os.Exit(1)
	}

	a := agent.New(client)
	scanner := bufio.NewScanner(os.Stdin)

	fmt.Println("Go Agent — escribe tu pregunta y presiona Enter. Ctrl+C para salir.")
	fmt.Println("Herramientas disponibles: get_current_time, calculator, get_weather")
	fmt.Println()

	for {
		fmt.Print("> ")
		if !scanner.Scan() {
			break
		}
		prompt := strings.TrimSpace(scanner.Text())
		if prompt == "" {
			continue
		}

		fmt.Println("Pensando...")
		response, err := a.Run(context.Background(), prompt)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n\n", err)
			continue
		}

		fmt.Println("\nAgente:", response)
		fmt.Println()
	}
}

// buildClient selects and configures the LLM provider from environment variables.
//
//	LLM_PROVIDER=anthropic  → Anthropic Claude (default)
//	LLM_PROVIDER=openai     → OpenAI or compatible (Groq, Mistral, etc.)
func buildClient() (llm.Client, error) {
	provider := os.Getenv("LLM_PROVIDER")
	if provider == "" {
		provider = "anthropic"
	}

	switch provider {
	case "anthropic":
		apiKey := os.Getenv("ANTHROPIC_API_KEY")
		if apiKey == "" {
			return nil, fmt.Errorf("ANTHROPIC_API_KEY not set")
		}
		return llm.NewAnthropicClient(apiKey), nil

	case "openai":
		apiKey := os.Getenv("OPENAI_API_KEY")
		if apiKey == "" {
			return nil, fmt.Errorf("OPENAI_API_KEY not set")
		}
		model := os.Getenv("OPENAI_MODEL")      // optional, defaults to gpt-4o-mini
		baseURL := os.Getenv("OPENAI_BASE_URL") // optional, for Groq/Mistral/etc.
		return llm.NewOpenAIClient(apiKey, model, baseURL), nil

	default:
		return nil, fmt.Errorf("unknown LLM_PROVIDER %q (valid: anthropic, openai)", provider)
	}
}
