import type { Dictionary } from "../../i18n";

interface FooterProps {
  t: Dictionary;
}

export function Footer({ t }: FooterProps) {
  const year = new Date().getFullYear();

  return (
    <footer className="mt-14">
      <div className="mx-auto max-w-6xl px-4 sm:px-6">
        <div className="border-border flex flex-col items-center justify-between gap-2 border-t py-6 text-xs sm:flex-row">
          <p className="text-muted-foreground">
            © {year}{" "}
            <a
              href="https://ursabits.dev"
              target="_blank"
              rel="noopener noreferrer"
              className="text-foreground hover:text-accent font-medium transition-colors"
            >
              UrsaBits
            </a>{" "}
            · tools.ursabits.dev
          </p>
          <p className="text-muted-foreground text-center sm:text-right">
            {t.footer.disclaimer}
          </p>
        </div>
      </div>
    </footer>
  );
}
